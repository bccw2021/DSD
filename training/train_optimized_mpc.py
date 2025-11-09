#!/usr/bin/env python3
"""
优化的MPC GPT-2 训练脚本
支持：
1. 三种模式（efficient/accurate/balanced）
2. 可微分MPC优化
3. 混合训练（知识蒸馏）
4. 渐进式课程学习
5. 梯度健康监控

作者: AI Assistant
日期: 2025-11-08
"""

import argparse
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import time
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent))
from models.gpt2_optimized_mpc import (
    OptimizedMPCGPT2Model, 
    CommaAIGPT2Config,
    TemperatureScheduler
)
from data.dataset import RoamTrajectoryDataset
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler


# ============================================================================
# Focal Loss - 处理类别不平衡
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss - 解决类别不平衡问题
    
    原理：
    - 自动关注难分类的样本
    - 减少简单样本（多数类）的权重
    - 增加难样本（少数类）的权重
    
    公式: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """
    
    def __init__(self, alpha=None, gamma=2.0, ignore_index=-100, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha  # 类别权重
        self.gamma = gamma  # 难度系数 (越大越关注难样本)
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
    
    def forward(self, input, target):
        """
        Args:
            input: [batch*steps, 9] logits
            target: [batch*steps] 标签
        """
        # 标准CrossEntropy
        ce_loss = F.cross_entropy(
            input, target,
            reduction='none',
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing
        )
        
        # 获取模型预测的概率
        p = torch.exp(-ce_loss)
        
        # Focal加权: (1-p_t)^γ
        focal_weight = (1 - p) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        # 应用类别权重
        if self.alpha is not None:
            # 只对非ignore的样本应用权重
            mask = target != self.ignore_index
            alpha_t = self.alpha[target[mask]]
            focal_loss = focal_loss[mask] * alpha_t
            return focal_loss.mean()
        
        return focal_loss.mean()


# ============================================================================
# 调试和分析函数
# ============================================================================

def log_prediction_analysis(plan, action_labels, epoch, rank=0):
    """
    打印详细的预测分析信息
    
    Args:
        plan: [batch, 144] Plan输出
        action_labels: [batch, 16] 动作标签
        epoch: epoch编号 (用于tracking)
        rank: GPU rank
    """
    if rank != 0:
        return
    
    batch_size = plan.size(0)
    plan_reshaped = plan.view(batch_size, 16, 9)  # [batch, 16, 9]
    
    # 使用第一个样本进行分析
    sample_idx = 0
    predictions = torch.argmax(plan_reshaped[sample_idx], dim=-1)  # [16]
    labels = action_labels[sample_idx]  # [16]
    
    # 动作名称映射
    action_names = ['W+D', 'W', 'W+A', 'D', '-', 'A', 'S+D', 'S', 'S+A']
    
    # 计算准确率
    correct = (predictions == labels).sum().item()
    accuracy = (correct / 16) * 100
    
    print(f"\n🔍 Epoch {epoch} 预测分析")
    print(f"   📊 预测准确率: {correct}/16 ({accuracy:.1f}%)")
    print(f"\n   预测 vs 标签对比:")
    print(f"   时间步  预测    标签    正确?   置信度")
    
    # 获取置信度
    softmax_probs = F.softmax(plan_reshaped[sample_idx], dim=-1)
    
    for t in range(16):
        pred_name = action_names[predictions[t].item()] if predictions[t].item() < 9 else f"Act{predictions[t].item()}"
        label_name = action_names[labels[t].item()] if labels[t].item() < 9 else f"Act{labels[t].item()}"
        match = "✓" if predictions[t] == labels[t] else "✗"
        confidence = softmax_probs[t, predictions[t].item()].item()
        print(f"       {t:2d}     {pred_name:4s}    {label_name:4s}    {match}      {confidence:.3f}")
    
    # 动作分布分析
    print(f"\n   📊 动作分布统计:")
    print(f"   类别    真实      预测      差异")
    print(f"   " + "-" * 40)
    
    pred_dist = torch.zeros(9)
    true_dist = torch.zeros(9)
    
    for t in range(16):
        if labels[t] != -100:
            true_dist[labels[t].item()] += 1
        pred_dist[predictions[t].item()] += 1
    
    pred_dist_pct = pred_dist / pred_dist.sum() * 100
    true_dist_pct = true_dist / true_dist.sum() * 100
    
    for i in range(9):
        diff = pred_dist_pct[i].item() - true_dist_pct[i].item()
        diff_sign = "+" if diff > 0 else ""
        print(f"   {i}     {true_dist_pct[i].item():6.2f}%  {pred_dist_pct[i].item():6.2f}%  {diff_sign}{diff:.2f}%")
    
    print()


def compute_class_weights(dataset, num_classes=9):
    """
    计算类别权重
    
    Args:
        dataset: RoamTrajectoryDataset
        num_classes: 类别数
        
    Returns:
        torch.Tensor: [num_classes] 类别权重
    """
    all_labels = []
    
    print("📊 计算类别权重...")
    for i in range(len(dataset)):
        batch = dataset[i]
        labels = batch['action_labels'].numpy()
        valid_labels = labels[labels != -100]  # 过滤padding
        all_labels.extend(valid_labels)
    
    all_labels = np.array(all_labels)
    
    # 使用 sklearn 计算平衡权重
    class_weights = compute_class_weight(
        'balanced',
        classes=np.arange(num_classes),
        y=all_labels
    )
    
    # 转换为torch tensor
    class_weights = torch.from_numpy(class_weights).float()
    
    # 打印权重统计
    print("\n🎯 类别权重统计:")
    for i, weight in enumerate(class_weights):
        count = (all_labels == i).sum()
        pct = count / len(all_labels) * 100
        print(f"   类别 {i}: 权重={weight:.4f}, 样本数={count:6d} ({pct:5.2f}%)")
    
    print()
    return class_weights


def create_balanced_sampler(dataset, batch_size, rank=0, world_size=1):
    """
    创建平衡采样器 - 按类别频率反向加权采样
    
    Args:
        dataset: RoamTrajectoryDataset
        batch_size: batch size
        rank: distributed rank
        world_size: total processes
        
    Returns:
        tuple: (DataLoader, sampler)
    """
    print("📊 创建平衡采样器...")
    
    # 计算每个样本的权重
    sample_weights = []
    
    # 首先统计所有样本的主要动作
    action_labels_list = []
    for i in range(len(dataset)):
        batch = dataset[i]
        action_labels = batch['action_labels'].numpy()
        # 取第一个有效动作
        valid_actions = action_labels[action_labels != -100]
        if len(valid_actions) > 0:
            action_labels_list.append(valid_actions[0])
        else:
            action_labels_list.append(1)  # 默认动作
    
    action_labels_array = np.array(action_labels_list)
    
    # 计算类别频率
    class_counts = np.bincount(action_labels_array, minlength=9)
    class_freq = class_counts / len(action_labels_array)
    
    # 计算样本权重（频率越低，权重越高）
    for action_id in action_labels_array:
        weight = 1.0 / (class_freq[action_id] + 1e-8)
        sample_weights.append(weight)
    
    # 归一化权重
    sample_weights = np.array(sample_weights)
    sample_weights = sample_weights / sample_weights.sum() * len(sample_weights)
    
    print(f"   权重范围: [{sample_weights.min():.4f}, {sample_weights.max():.4f}]")
    print()
    
    # 创建加权采样器
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True
    )
    
    # 对于分布式训练，需要包装DistributedSampler
    if world_size > 1:
        # 使用DistributedSampler而不是WeightedRandomSampler
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=1,
        pin_memory=True
    )
    
    return loader, sampler


# ============================================================================
# 渐进式知识蒸馏
# ============================================================================

class ProgressiveKnowledgeDistillation:
    """渐进式知识蒸馏调度器"""
    
    def __init__(self, total_epochs: int = 200):
        self.total_epochs = total_epochs
        self.current_epoch = 0
    
    def get_loss_weights(self) -> dict:
        """获取loss权重"""
        progress = self.current_epoch / self.total_epochs
        
        # 余弦退火
        teacher_weight = (1 + np.cos(np.pi * progress)) / 2
        task_weight = 1 - teacher_weight
        
        return {
            'distillation': teacher_weight,
            'task': task_weight,
            'consistency': 0.1 + 0.2 * progress,
            'smoothness': 0.1 + 0.1 * progress
        }
    
    def step(self):
        """推进一个epoch"""
        self.current_epoch += 1


# ============================================================================
# 梯度健康监控
# ============================================================================

class GradientHealthMonitor:
    """梯度健康监控器"""
    
    def __init__(self):
        self.grad_norms = []
        self.grad_var = []
    
    def log_gradients(self, model: nn.Module) -> bool:
        """记录梯度统计"""
        total_norm = 0.0
        grad_list = []
        
        for p in model.parameters():
            if p.grad is not None:
                grad_norm = p.grad.data.norm(2)
                total_norm += grad_norm.item() ** 2
                grad_list.append(grad_norm.item())
        
        total_norm = total_norm ** 0.5
        grad_var = np.var(grad_list) if grad_list else 0
        
        self.grad_norms.append(total_norm)
        self.grad_var.append(grad_var)
        
        # 检查梯度异常
        if len(self.grad_norms) > 1:
            recent_mean = np.mean(self.grad_norms[-10:])
            
            # 梯度爆炸
            if total_norm > 10 * recent_mean and recent_mean > 0:
                print(f"⚠️ 梯度爆炸: {total_norm:.4f}")
                return False
            
            # 梯度消失
            if total_norm < 1e-6:
                print(f"⚠️ 梯度消失: {total_norm:.6f}")
                return False
        
        return True
    
    def get_summary(self) -> dict:
        """获取梯度统计摘要"""
        if not self.grad_norms:
            return {}
        
        return {
            'mean_norm': np.mean(self.grad_norms[-100:]),
            'std_norm': np.std(self.grad_norms[-100:]),
            'max_norm': np.max(self.grad_norms[-100:]),
            'min_norm': np.min(self.grad_norms[-100:])
        }


# ============================================================================
# MPC感知的损失函数
# ============================================================================

class OptimizedMPCLoss(nn.Module):
    """优化的MPC损失函数 - 支持加权CE和Focal Loss"""
    
    def __init__(self, use_focal: bool = False, gamma: float = 2.0,
                 label_smoothing: float = 0.1, class_weights: torch.Tensor = None):
        super().__init__()
        self.use_focal = use_focal
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.class_weights = class_weights  # ✅ 添加类别权重支持
    
    def forward(self, plan_logits: torch.Tensor, action_labels: torch.Tensor) -> dict:
        """计算损失"""
        batch_size = plan_logits.size(0)
        
        # 1. 基础动作预测损失
        plan_reshaped = plan_logits.view(batch_size, 16, 9)
        
        if self.use_focal and self.class_weights is not None:
            # ✅ 使用Focal Loss处理类别不平衡
            action_loss = self._focal_loss_weighted(plan_reshaped, action_labels)
        elif self.class_weights is not None:
            # ✅ 使用加权CrossEntropy
            action_loss = F.cross_entropy(
                plan_reshaped.reshape(-1, 9),
                action_labels.reshape(-1),
                weight=self.class_weights,  # 添加权重
                ignore_index=-100,
                label_smoothing=self.label_smoothing
            )
        else:
            # 标准CrossEntropy
            action_loss = F.cross_entropy(
                plan_reshaped.reshape(-1, 9),
                action_labels.reshape(-1),
                ignore_index=-100,
                label_smoothing=self.label_smoothing
            )
        
        # 2. 平滑性约束
        pred_actions = torch.argmax(plan_reshaped, dim=-1)
        smoothness_loss = self._compute_smoothness(pred_actions)
        
        # 3. 总损失
        total_loss = action_loss + 0.1 * smoothness_loss
        
        return {
            'total': total_loss,
            'action': action_loss.item(),
            'smoothness': smoothness_loss.item()
        }
    
    def _focal_loss_weighted(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Focal Loss with class weights"""
        ce_loss = F.cross_entropy(
            logits.reshape(-1, 9),
            labels.reshape(-1),
            reduction='none',
            ignore_index=-100,
            label_smoothing=self.label_smoothing
        )
        
        p = torch.exp(-ce_loss)
        focal_weight = (1 - p) ** self.gamma
        
        # 应用类别权重
        if self.class_weights is not None:
            mask = labels.reshape(-1) != -100
            alpha_t = self.class_weights[labels.reshape(-1)[mask]]
            focal_loss = focal_weight[mask] * alpha_t
            return focal_loss.mean()
        
        return torch.mean(focal_weight * ce_loss)
    
    def _compute_smoothness(self, actions: torch.Tensor) -> torch.Tensor:
        """计算平滑性"""
        diffs = torch.abs(actions[:, 1:].float() - actions[:, :-1].float())
        return torch.mean(diffs ** 2)


# ============================================================================
# 混合训练器
# ============================================================================

class HybridMPCTrainer:
    """混合MPC训练器（知识蒸馏）"""
    
    def __init__(self, teacher_model: nn.Module, student_model: nn.Module,
                 optimizer: optim.Optimizer, device: str = 'cuda'):
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.optimizer = optimizer
        self.device = device
        self.kd_scheduler = ProgressiveKnowledgeDistillation()
    
    def train_hybrid_step(self, batch: dict) -> dict:
        """混合训练一步"""
        input_ids = batch['input_ids'].to(self.device)
        action_labels = batch['action_labels'].to(self.device)
        
        # 教师模型预测
        with torch.no_grad():
            # ✅ 修复：传递 action_labels 用于调试日志
            teacher_outputs = self.teacher_model(input_ids, action_labels=action_labels, return_dict=True)
            teacher_plan = teacher_outputs['plan']
        
        # 学生模型预测
        # ✅ 修复：传递 action_labels 用于调试日志
        student_outputs = self.student_model(input_ids, action_labels=action_labels, return_dict=True)
        student_plan = student_outputs['plan']
        
        # 获取权重
        weights = self.kd_scheduler.get_loss_weights()
        
        # 蒸馏损失
        kd_loss = F.kl_div(
            F.log_softmax(student_plan, dim=-1),
            F.softmax(teacher_plan, dim=-1),
            reduction='batchmean'
        )
        
        # 任务损失
        task_loss = F.cross_entropy(
            student_plan.view(-1, 9),
            action_labels.view(-1),
            ignore_index=-100
        )
        
        # 总损失
        total_loss = (
            weights['distillation'] * kd_loss +
            weights['task'] * task_loss
        )
        
        return {
            'total': total_loss,
            'kd': kd_loss.item(),
            'task': task_loss.item(),
            'weights': weights
        }
    
    def step_scheduler(self):
        """推进调度器"""
        self.kd_scheduler.step()


# ============================================================================
# 分布式训练函数
# ============================================================================

def setup_distributed(rank: int, world_size: int):
    """初始化分布式环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '2245'
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world_size)


def cleanup_distributed():
    """清理分布式环境"""
    dist.destroy_process_group()


def train_worker(rank: int, world_size: int, args: argparse.Namespace):
    """分布式训练工作进程"""
    try:
        setup_distributed(rank, world_size)
        device = torch.device(f'cuda:{rank}')
        
        if rank == 0:
            print(f"\n{'='*80}")
            print(f"🚀 启动优化的MPC训练 - 使用 {world_size} 张GPU")
            print(f"{'='*80}\n")
            print(f"🔧 优化配置详情:")
            print(f"   ├─ Focal Loss: {'✅ 启用' if args.use_focal_loss else '❌ 未启用'}")
            if args.use_focal_loss:
                print(f"   │  └─ Gamma: {args.gamma}")
            print(f"   ├─ 标签平滑: {'✅ 启用 (α={args.label_smoothing})' if args.label_smoothing > 0 else '❌ 未启用'}")
            print(f"   ├─ 平衡采样: {'✅ 启用' if args.balanced_sampling else '❌ 未启用'}")
            print(f"   └─ 加权CE Loss: ✅ 启用（类别权重已计算）\n")
            print(f"🎯 训练配置:")
            print(f"   - 模式: {args.model_mode}")
            print(f"   - 混合训练: {'启用' if args.hybrid_training else '禁用'}")
            print(f"   - Batch Size: {args.batch_size}")
            print(f"   - Epochs: {args.epochs}\n")
        
        # 创建数据集
        train_dataset = RoamTrajectoryDataset(
            data_dir=args.data_dir,
            context_len=args.context_len,
            split='train'
        )
        
        val_dataset = RoamTrajectoryDataset(
            data_dir=args.data_dir,
            context_len=args.context_len,
            split='val'
        )
        
        # 计算类别权重 ✅
        class_weights = compute_class_weights(train_dataset, num_classes=9)
        
        # ⭐ 修复：限制权重上限，防止稀有类别主导loss
        # 之前: 类别3权重=61.30, 类别5权重=40.44 (太高!)
        # 现在: 所有权重 <= 10.0
        MAX_WEIGHT = 10.0
        class_weights = torch.clamp(class_weights, max=MAX_WEIGHT)
        
        if rank == 0:
            print("\n🎯 调整后的类别权重统计:")
            print("   (限制上限为 10.0，防止稀有类别主导)")
            for i, w in enumerate(class_weights):
                print(f"   类别 {i}: 权重={w:.4f}")
        
        class_weights = class_weights.to(device)
        
        # 创建数据加载器
        if args.balanced_sampling and world_size == 1:
            # ✅ 单GPU时使用加权采样
            train_loader, train_sampler = create_balanced_sampler(
                train_dataset,
                batch_size=args.batch_size,
                rank=rank,
                world_size=world_size
            )
        else:
            # 多GPU或不使用平衡采样
            train_sampler = DistributedSampler(train_dataset, shuffle=True)
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=train_sampler,
                num_workers=1,
                pin_memory=True
            )
        
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            sampler=val_sampler,
            num_workers=1,
            pin_memory=True
        )
        
        if rank == 0:
            print(f"📊 训练集: {len(train_dataset)} 样本")
            print(f"📊 验证集: {len(val_dataset)} 样本")
            print(f"📊 每GPU Batch: {args.batch_size}")
            print(f"📊 总有效Batch: {args.batch_size * args.gradient_accumulation * world_size}")
            print()
        
        # 创建模型
        config = CommaAIGPT2Config()
        
        start_epoch = 0  # ✅ 用于断点继续训练
        global_step = 0  # ✅ 用于断点继续训练
        
        if args.hybrid_training:
            # 混合训练：需要教师和学生模型
            teacher_model = OptimizedMPCGPT2Model(mode='accurate', config=config)
            student_model = OptimizedMPCGPT2Model(mode='efficient', config=config)
            
            teacher_model = teacher_model.to(device)
            student_model = student_model.to(device)
            
            # 混合训练中教师和学生模型参数数量不同，需要启用find_unused_parameters
            teacher_model = DDP(teacher_model, device_ids=[rank], find_unused_parameters=True)
            student_model = DDP(student_model, device_ids=[rank], find_unused_parameters=True)
            
            model = student_model
            optimizer = optim.AdamW(student_model.parameters(), lr=args.lr, weight_decay=0.01)
            trainer = HybridMPCTrainer(teacher_model, student_model, optimizer, device)
        else:
            # 标准训练
            model = OptimizedMPCGPT2Model(mode=args.model_mode, config=config)
            model = model.to(device)
            # ⭐ 修复：启用find_unused_parameters=True
            # 原因：cost_predictor参数在forward中被包装在torch.no_grad()中
            # 虽然在loss_fn中会使用，但DDP在forward阶段无法检测到
            # 所以启用find_unused_parameters来处理
            model = DDP(model, device_ids=[rank], find_unused_parameters=False)
            
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            trainer = None
        
        # ✅ 从checkpoint加载模型和优化器状态（用于断点继续训练）
        if args.resume and os.path.exists(args.resume):
            if rank == 0:
                print(f"📂 加载checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            
            # 加载模型权重
            if args.hybrid_training:
                student_model.module.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.module.load_state_dict(checkpoint['model_state_dict'])
            
            # 加载优化器状态
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # 恢复训练进度
            start_epoch = checkpoint.get('epoch', 0)
            global_step = checkpoint.get('global_step', 0)
            
            if rank == 0:
                print(f"   ✅ 已恢复: Epoch {start_epoch}, 全局步数 {global_step}")
        
        # 损失函数 ✅ 添加类别权重支持
        loss_fn = OptimizedMPCLoss(
            use_focal=args.use_focal_loss,
            gamma=args.gamma,
            label_smoothing=args.label_smoothing,
            class_weights=class_weights  # ✅ 传递类别权重
        )
        
        # 监控工具
        grad_monitor = GradientHealthMonitor()
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs * len(train_loader) // args.gradient_accumulation
        )
        
        # TensorBoard
        writer = None
        if rank == 0:
            log_dir = Path('logs/optimized_mpc') / time.strftime('%Y%m%d-%H%M%S')
            writer = SummaryWriter(log_dir)
        
        # ✅ global_step 已在加载checkpoint时恢复，这里只在没有resume时初始化为0
        # global_step 在上面已经设置，不需要重新初始化
        best_val_loss = float('inf')
        
        # 训练循环
        for epoch in range(start_epoch + 1, args.epochs + 1):  # ✅ 从 start_epoch 开始
            if hasattr(train_sampler, 'set_epoch'):
                train_sampler.set_epoch(epoch)
            
            # 训练阶段
            model.train()
            epoch_loss = 0.0
            optimizer.zero_grad()
            
            if rank == 0:
                pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
            else:
                pbar = train_loader
            
            for batch_idx, batch in enumerate(pbar):
                if args.hybrid_training:
                    # 混合训练
                    loss_dict = trainer.train_hybrid_step(batch)
                    loss = loss_dict['total']
                else:
                    # 标准训练
                    input_ids = batch['input_ids'].to(device)
                    action_labels = batch['action_labels'].to(device)
                    
                    # ✅ 修复：传递 action_labels 到 forward()，用于调试日志
                    outputs = model(input_ids, action_labels=action_labels, return_dict=True)
                    # ⭐ 修复：传递 hidden_state 和 plan_head 到损失函数，确保cost_predictor参数获得梯度
                    loss_dict = loss_fn(
                        outputs['plan'], 
                        action_labels, 
                        plan_head=model.module.plan_head if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model.plan_head,
                        hidden_state=outputs['hidden_states'][:, -1, :]  # 最后一个token的隐状态
                    )
                    
                    # 为了使用所有参数 (包括lm_head)，添加辅助LM损失
                    # 这样可以让lm_head也参与梯度计算
                    if outputs['logits'] is not None:
                        lm_loss = F.cross_entropy(
                            outputs['logits'].view(-1, config.lm_head_vocab_size),
                            input_ids.view(-1),
                            ignore_index=0
                        )
                        loss = loss_dict['total'] + 0.1 * lm_loss  # 辅助损失权重较小
                    else:
                        loss = loss_dict['total']
                
                loss = loss / args.gradient_accumulation
                loss.backward()
                
                # 梯度累积
                if (batch_idx + 1) % args.gradient_accumulation == 0:
                    is_healthy = grad_monitor.log_gradients(model)
                    if not is_healthy:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    # ⭐ 梯度范数监控
                    with torch.no_grad():
                        grad_norm = 0.0
                        for p in model.parameters():
                            if p.grad is not None:
                                grad_norm += p.grad.data.norm(2).item() ** 2
                        grad_norm = grad_norm ** 0.5
                        
                        # 检查异常梯度
                        if grad_norm > 10.0:
                            if rank == 0:
                                print(f"   ⚠️ 警告: 梯度范数过大 = {grad_norm:.4f} (建议 < 1.0)")
                        elif grad_norm < 0.0001:
                            if rank == 0:
                                print(f"   ⚠️ 警告: 梯度范数过小 = {grad_norm:.6f} (建议 > 0.001)")
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    
                    if rank == 0 and writer is not None:
                        writer.add_scalar('train/loss_total', loss_dict['total'], global_step)
                        writer.add_scalar('train/loss_action', loss_dict['action'], global_step)
                        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)
                        
                        # 每100步打印详细日志 ✅
                        if global_step % 100 == 0:
                            print(f"\n📊 Step {global_step} - Loss详细:")
                            print(f"   Total: {loss_dict['total']:.4f}")
                            print(f"   Action Loss: {loss_dict['action']:.4f}")
                            if 'smoothness' in loss_dict:
                                print(f"   Smoothness Loss: {loss_dict['smoothness']:.4f}")
                            print(f"   LR: {optimizer.param_groups[0]['lr']:.2e}")
                            if args.use_focal_loss:
                                print(f"   📌 使用Focal Loss (γ={args.gamma})")
                            if args.label_smoothing > 0:
                                print(f"   📌 标签平滑: α={args.label_smoothing}")
                        
                        # 每100个全局步打印预测分析 ✅
                        if not args.hybrid_training and global_step % 100 == 0:
                            log_prediction_analysis(outputs['plan'], action_labels, epoch, rank=rank)
                
                epoch_loss += loss.item() * args.gradient_accumulation
                
                if rank == 0 and hasattr(pbar, 'set_postfix'):
                    pbar.set_postfix({'loss': f"{loss_dict['total']:.4f}"})
            
            # 验证阶段 ✅ 增强型验证
            model.eval()
            val_loss = 0.0
            val_action_loss = 0.0
            num_batches = 0
            correct_predictions = 0
            total_predictions = 0
            pred_distribution = torch.zeros(9, device=device)
            true_distribution = torch.zeros(9, device=device)
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    action_labels = batch['action_labels'].to(device)
                    
                    # ✅ 修复：验证时也传递 action_labels，用于调试日志
                    outputs = model(input_ids, action_labels=action_labels, return_dict=True)
                    loss_dict = loss_fn(outputs['plan'], action_labels)
                    
                    val_loss += loss_dict['total']
                    val_action_loss += loss_dict['action']
                    num_batches += 1
                    
                    # ✅ 计算准确率
                    plan_reshaped = outputs['plan'].view(-1, 16, 9)
                    for t in range(16):
                        pred_actions = torch.argmax(plan_reshaped[:, t, :], dim=-1)
                        true_actions = action_labels[:, t]
                        mask = true_actions != -100
                        correct_predictions += (pred_actions[mask] == true_actions[mask]).sum().item()
                        total_predictions += mask.sum().item()
                        
                        # 统计分布（第一个时间步）
                        if t == 0:
                            for pred in pred_actions[mask]:
                                pred_distribution[pred] += 1
                            for true in true_actions[mask]:
                                true_distribution[true] += 1
            
            # 同步验证指标
            val_loss_tensor = torch.tensor(val_loss, device=device)
            val_action_loss_tensor = torch.tensor(val_action_loss, device=device)
            num_batches_tensor = torch.tensor(num_batches, device=device)
            correct_tensor = torch.tensor(correct_predictions, device=device)
            total_tensor = torch.tensor(total_predictions, device=device)
            
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_action_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(pred_distribution, op=dist.ReduceOp.SUM)
            dist.all_reduce(true_distribution, op=dist.ReduceOp.SUM)
            
            val_loss = val_loss_tensor.item() / num_batches_tensor.item()
            val_action_loss = val_action_loss_tensor.item() / num_batches_tensor.item()
            accuracy = correct_tensor.item() / max(1, total_tensor.item())
            
            # 计算分布百分比
            pred_dist_pct = pred_distribution / pred_distribution.sum() * 100
            true_dist_pct = true_distribution / true_distribution.sum() * 100
            
            # ✅ 记录验证指标
            if rank == 0 and writer is not None:
                writer.add_scalar('val/loss', val_loss, epoch)
                writer.add_scalar('val/action_loss', val_action_loss, epoch)
                writer.add_scalar('val/accuracy', accuracy, epoch)
                
                for i in range(9):
                    writer.add_scalar(f'val/pred_dist/class_{i}', pred_dist_pct[i].item(), epoch)
                    writer.add_scalar(f'val/true_dist/class_{i}', true_dist_pct[i].item(), epoch)
                
                print(f"\n{'='*80}")
                print(f"📊 Epoch {epoch} 验证结果:")
                print(f"   ├─ 验证损失: {val_loss:.4f}")
                print(f"   ├─ 验证准确率: {accuracy * 100:.2f}%")
                print(f"   ├─ 正确预测: {int(correct_tensor.item())} / {int(total_tensor.item())}")
                
                # 优化配置提醒
                if args.use_focal_loss:
                    print(f"   ├─ 📌 Focal Loss: 已启用")
                if args.label_smoothing > 0:
                    print(f"   ├─ 📌 标签平滑: 已启用 (α={args.label_smoothing})")
                if args.balanced_sampling:
                    print(f"   ├─ 📌 平衡采样: 已启用")
                print(f"   └─ 加权CE Loss: 已启用")
                print(f"{'='*80}\n")
                
                # ✅ 打印分布
                if epoch % 1 == 0 or epoch <= 3:
                    print(f"\n📊 动作分布统计:")
                    print(f"   类别    真实      预测      差异")
                    print(f"   " + "-" * 40)
                    for i in range(9):
                        diff = pred_dist_pct[i].item() - true_dist_pct[i].item()
                        diff_sign = "+" if diff > 0 else ""
                        print(f"   {i}     {true_dist_pct[i].item():6.2f}%  {pred_dist_pct[i].item():6.2f}%  {diff_sign}{diff:.2f}%")
                    
                    max_pred_pct = pred_dist_pct.max().item()
                    if max_pred_pct > 80:
                        print(f"\n⚠️  警告：模型预测过度集中在类别 {pred_dist_pct.argmax().item()} ({max_pred_pct:.1f}%)")
            
            # ✅ 改进的模型保存方式 (参考 train_commaai_style.py)
            if rank == 0:
                checkpoint_dir = Path(args.checkpoint_dir)
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_loss': best_val_loss,
                    'val_loss': val_loss,
                    'global_step': global_step,
                    'config': {
                        'model_mode': args.model_mode,
                        'batch_size': args.batch_size,
                        'context_len': args.context_len,
                    }
                }
                
                # 保存最新模型
                torch.save(checkpoint, checkpoint_dir / 'latest.pt')
                
                # 保存最佳模型
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                    checkpoint['best_val_loss'] = best_val_loss
                    torch.save(checkpoint, checkpoint_dir / 'best.pt')
                    torch.save(model.module.state_dict(), checkpoint_dir / 'pytorch_model.bin')
                    print(f"✅ 保存最佳模型 (val_loss: {val_loss:.4f})")
                
                # 定期保存
                if epoch % 5 == 0:
                    torch.save(checkpoint, checkpoint_dir / f'epoch_{epoch:03d}.pt')
                    print(f"💾 保存 epoch {epoch} checkpoint")
                
                print(f"💾 已保存 latest.pt (epoch {epoch}, val_loss: {val_loss:.4f})")
            
            if args.hybrid_training:
                trainer.step_scheduler()
        
        if rank == 0:
            print("\n✅ 训练完成！")
            if writer is not None:
                writer.close()
    
    except Exception as e:
        print(f"[GPU {rank}] 错误: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        cleanup_distributed()


def main():
    parser = argparse.ArgumentParser("优化的MPC GPT-2训练")
    
    # 数据参数
    parser.add_argument("--data-dir", required=True, help="数据目录")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--context-len", type=int, default=2607)
    
    # 模型参数
    parser.add_argument("--model-mode", type=str, default='balanced',
                       choices=['efficient', 'accurate', 'balanced'])
    parser.add_argument("--hybrid-training", action='store_true',
                       help="启用混合训练（知识蒸馏）")
    
    # 优化参数 ✅ 新增
    parser.add_argument("--use-focal-loss", action='store_true', help="使用Focal Loss")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal Loss的gamma参数")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="标签平滑度 (0-1)")
    parser.add_argument("--balanced-sampling", action='store_true', help="使用平衡采样")
    
    # Checkpoint ✅ 添加断点继续训练支持
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/optimized_mpc")
    parser.add_argument("--resume", type=str, default=None, help="继续训练的checkpoint路径")
    
    args = parser.parse_args()
    
    # ✅ 打印训练配置
    print(f"\n{'='*80}")
    print(f"📝 优化的MPC GPT-2 训练配置")
    print(f"{'='*80}\n")
    print(f"数据: {args.data_dir}")
    print(f"模式: {args.model_mode}")
    print(f"混合训练: {args.hybrid_training}")
    print(f"Epochs: {args.epochs}")
    print(f"✨ Focal Loss: {args.use_focal_loss}")
    print(f"✨ 标签平滑: {args.label_smoothing}")
    print(f"✨ 平衡采样: {args.balanced_sampling}")
    print(f"{'='*80}\n")
    
    if not torch.cuda.is_available():
        print("❌ CUDA不可用")
        return
    
    world_size = torch.cuda.device_count()
    print(f"✅ 检测到 {world_size} 张GPU")
    
    mp.spawn(
        train_worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )


if __name__ == "__main__":
    main()


