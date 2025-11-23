#!/usr/bin/env python3
"""
改进版 Comma.ai 风格 GPT-2 模型训练脚本
包含以下优化：
1. 加权CrossEntropy处理类别不平衡
2. Focal Loss关注难分类样本
3. 平衡采样提高少数类学习
4. Label Smoothing减少过度自信

作者: canpan
日期: 2025-11-07
"""
import argparse
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, WeightedRandomSampler
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import time
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import socket
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from typing import Dict, Optional

import sys
sys.path.append(str(Path(__file__).parent))
from models.gpt2_commaai_style import create_commaai_gpt2_model
from data.dataset import RoamTrajectoryDataset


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


def log_prediction_debug(plan_logits, action_labels, pad_mask=None, *, horizon=16, global_step=0, rank=0):
    """
    打印预测调试信息

    Args:
        plan_logits: [batch, 144] 或 [batch, horizon, action_dim] 计划头logits
        action_labels: [batch, 16] 动作标签
        pad_mask: [batch, horizon] bool，True表示有效动作；若为空则使用 action_labels != -100
        horizon: 规划步数（默认16）
        global_step: 当前全局步数（用于标注日志）
        rank: GPU rank
    """
    if rank != 0:
        return
    
    if plan_logits.dim() == 2:
        batch_size = plan_logits.size(0)
        plan_reshaped = plan_logits.view(batch_size, horizon, -1)
    else:
        plan_reshaped = plan_logits
        batch_size = plan_reshaped.size(0)
        horizon = plan_reshaped.size(1)
    
    if pad_mask is None:
        pad_mask = action_labels != -100
    pad_mask = pad_mask.bool()
    valid_rows = pad_mask.any(dim=1)
    sample_idx = torch.where(valid_rows)[0][0].item() if valid_rows.any() else 0
    predictions = torch.argmax(plan_reshaped[sample_idx], dim=-1)
    labels = action_labels[sample_idx]
    valid_steps = pad_mask[sample_idx]
    
    # 动作名称映射
    action_names = ['W+D', 'W', 'W+A', 'D', '-', 'A', 'S+D', 'S', 'S+A']
    
    # 计算准确率
    matches = (predictions == labels) & valid_steps
    total_valid = valid_steps.sum().item()
    correct = matches.sum().item()
    accuracy = (correct / max(1, total_valid)) * 100
    valid_indices = torch.nonzero(valid_steps).squeeze(-1)
    pred_list = []
    label_list = []
    for idx in valid_indices:
        pred_idx = predictions[idx].item()
        label_idx = labels[idx].item()
        pred_list.append(action_names[pred_idx] if pred_idx < len(action_names) else f"Act{pred_idx}")
        label_list.append(action_names[label_idx] if label_idx < len(action_names) else f"Act{label_idx}")
    
    print(f"\n🔍 Step {global_step} 调试信息")
    print(f"   📊 有效步数: {total_valid} / {horizon}")
    print(f"   📊 预测准确率: {correct}/{total_valid} ({accuracy:.1f}%)")
    print(f"   预测动作: [{', '.join(pred_list)}]")
    print(f"   真实标签: [{', '.join(label_list)}]\n")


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
    print(f"   少数类权重 (类别0): {sample_weights[action_labels_array==0].mean():.4f}")
    print(f"   多数类权重 (类别1): {sample_weights[action_labels_array==1].mean():.4f}")
    
    # 创建加权采样器
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True
    )
    
    # 对于分布式训练，需要包装DistributedSampler
    if world_size > 1:
        # 使用DistributedSampler而不是WeightedRandomSampler
        # 因为WeightedRandomSampler不支持分布式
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
    
    print()
    return loader, sampler


def find_free_port():
    """自动找一个空闲的端口"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.listen(1)
        port = s.getsockname()[1]
    return str(port)


def setup_distributed(rank, world_size):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '2245'
    
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world_size)


def cleanup_distributed():
    """清理分布式环境"""
    dist.destroy_process_group()


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, rank=0):
    """
    加载checkpoint
    
    Returns:
        dict: 包含 start_epoch, global_step, best_val_loss
    """
    if rank == 0:
        print(f"\n📂 加载checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # 加载scheduler状态
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    # 提取训练状态
    start_epoch = checkpoint.get('epoch', 0) + 1
    global_step = checkpoint.get('global_step', 0)
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    
    if rank == 0:
        print(f"✅ Checkpoint加载成功")
        print(f"   - 从epoch {start_epoch} 继续训练")
        print(f"   - 全局步数: {global_step}")
        print(f"   - 最佳验证损失: {best_val_loss:.4f}")
    
    return {
        'start_epoch': start_epoch,
        'global_step': global_step,
        'best_val_loss': best_val_loss
    }


def load_hybrid_weights(model, hybrid_path, rank=0):
    """
    加载混合权重（ONNX + HuggingFace）
    
    Args:
        model: CommaAIGPT2Model实例
        hybrid_path: 混合权重文件路径 (pytorch_hybrid_loaded.pt)
        rank: GPU rank
    """
    if rank == 0:
        print(f"\n📥 加载混合权重: {hybrid_path}")
        print(f"   来源: ONNX (Embedding, LM Head, Plan Head) + HuggingFace (Transformer)")
    
    try:
        # 加载混合权重
        hybrid_dict = torch.load(hybrid_path, map_location='cpu')
        
        # 获取当前模型的state_dict
        model_dict = model.state_dict()
        
        # 统计加载的权重
        loaded_count = 0
        loaded_params = 0
        
        # 逐个加载权重
        for k, v in hybrid_dict.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                model_dict[k] = v
                loaded_count += 1
                loaded_params += v.numel()
                if rank == 0 and loaded_count <= 10:  # 只打印前10个
                    print(f"  ✅ 加载: {k} {list(v.shape)}")
            else:
                if rank == 0:
                    print(f"  ⚠️  跳过: {k} (形状不匹配或不存在)")
        
        # 加载到模型
        model.load_state_dict(model_dict)
        
        if rank == 0:
            total_params = sum(p.numel() for p in model.parameters())
            print(f"\n✅ 混合权重加载成功")
            print(f"   加载参数: {loaded_count} 个")
            print(f"   加载参数量: {loaded_params:,} ({loaded_params/1e6:.2f}M)")
            print(f"   模型总参数: {total_params:,} ({total_params/1e6:.2f}M)")
            print(f"   覆盖率: {loaded_params/total_params*100:.1f}%")
    
    except FileNotFoundError:
        if rank == 0:
            print(f"\n❌ 错误: 混合权重文件不存在 {hybrid_path}")
            print(f"\n💡 请先生成混合权重文件:")
            print(f"   cd canpan_model")
            print(f"   python3 load_hybrid_weights.py --output-path pytorch_hybrid_loaded.pt")
        raise
    except Exception as e:
        if rank == 0:
            print(f"\n❌ 加载混合权重出错: {e}")
        raise


def load_pretrained_gpt2(model, pretrained_path, rank=0):
    """
    从你们的预训练模型加载GPT-2权重
    
    Args:
        model: CommaAIGPT2Model实例
        pretrained_path: 预训练模型路径 (pytorch_model.bin或.pt)
        rank: GPU rank
    """
    if rank == 0:
        print(f"\n📥 加载预训练GPT-2权重: {pretrained_path}")
    
    # 加载预训练权重
    pretrained_dict = torch.load(pretrained_path, map_location='cpu')
    
    # 如果是完整checkpoint，提取model_state_dict
    if 'model_state_dict' in pretrained_dict:
        pretrained_dict = pretrained_dict['model_state_dict']
    
    # 获取当前模型的state_dict
    model_dict = model.state_dict()
    
    # 过滤：只加载GPT-2 transformer的权重
    pretrained_dict_filtered = {}
    for k, v in pretrained_dict.items():
        # 匹配transformer相关的键
        if k.startswith('transformer.'):
            if k in model_dict and v.shape == model_dict[k].shape:
                pretrained_dict_filtered[k] = v
                if rank == 0:
                    print(f"  ✅ 加载: {k}")
            else:
                if rank == 0:
                    print(f"  ⚠️  跳过: {k} (形状不匹配或不存在)")
    
    # 更新模型权重
    model_dict.update(pretrained_dict_filtered)
    model.load_state_dict(model_dict)
    
    if rank == 0:
        print(f"✅ 成功加载 {len(pretrained_dict_filtered)} 个预训练参数")
        print(f"   - LM Head和Plan Head将从头训练")


def compute_loss(
    model_outputs: Dict[str, torch.Tensor],
    action_labels: torch.Tensor,
    *,
    plan_head_type: str = "act",
    lm_labels: Optional[torch.Tensor] = None,
    lm_weight: float = 0.1,
    plan_weight: float = 1.5,
    kl_weight: float = 0.05,
    pad_weight: float = 0.1,
    class_weights: Optional[torch.Tensor] = None,
    use_focal_loss: bool = False,
    gamma: float = 2.0,
    label_smoothing: float = 0.0,
    device: str = 'cuda'
):
    """计算综合loss（兼容ONNX/ACT计划头）。"""

    logits = model_outputs['logits']  # GPT-2 语言模型输出，用于计算LM loss

    # 1. 语言建模loss (可选，作为自回归损失)
    if lm_labels is not None and lm_weight > 0:
        shift_logits = logits[:, :-1, :].contiguous()  # 对齐输入输出（预测下一个token）
        shift_labels = lm_labels[:, 1:].contiguous()

        autoregressive_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),  # 展平后计算标准CE
            shift_labels.view(-1),
            ignore_index=-100,  # 忽略padding token
            label_smoothing=label_smoothing  # 支持标签平滑
        )
    else:
        autoregressive_loss = torch.tensor(0.0, device=device)  # 未启用LM loss时置零

    plan_bc_loss = torch.tensor(0.0, device=device)  # 初始化行为克隆损失
    pad_loss = torch.tensor(0.0, device=device)  # 初始化padding判别损失
    kl_loss = torch.tensor(0.0, device=device)  # 初始化KL损失

    if plan_head_type == "act":  # ACT模式：使用连续动作概率 + 潜变量
        plan_actions = model_outputs['plan_actions']  # [B, H, A] 预测动作logits
        pad_logits = model_outputs['plan_pad_logits']  # [B, H] padding预测logits
        mu = model_outputs['plan_mu']  # 潜变量均值
        logvar = model_outputs['plan_logvar']  # 潜变量log方差

        valid_mask = action_labels != -100  # True表示该步存在真实动作
        safe_labels = torch.clamp(action_labels, min=0)  # 将被mask的值截断为0，保证one_hot合法
        target_one_hot = F.one_hot(safe_labels, num_classes=plan_actions.size(-1)).float()  # 将动作标签转换为one-hot
        target_one_hot = target_one_hot.to(plan_actions.device)

        pred_probs = torch.softmax(plan_actions, dim=-1)  # 将logits转为概率
        l1 = F.l1_loss(pred_probs, target_one_hot, reduction='none')  # 逐元素L1，作为行为克隆监督
        valid_mask_float = valid_mask.unsqueeze(-1).float()  # [B, H, 1] 有效位置mask
        valid_elements = valid_mask_float.sum().clamp(min=1.0)  # 统计有效元素个数防止除零
        plan_bc_loss = (l1 * valid_mask_float).sum() / valid_elements  # 仅对有效步骤求平均

        pad_targets = valid_mask.float()  # padding目标：有效步为1、填充步为0
        pad_loss = F.binary_cross_entropy_with_logits(pad_logits, pad_targets)  # BCE监督padding预测

        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()  # VAE标准KL项

    else:  # ONNX模式：分类CE或Focal Loss
        plan = model_outputs['plan']  # [B, 144]
        batch_size = plan.size(0)
        plan_reshaped = plan.view(batch_size, 16, 9)  # 还原为[B, H, A]

        if use_focal_loss and class_weights is not None:
            focal_loss_fn = FocalLoss(
                alpha=class_weights.to(device),  # 类别权重
                gamma=gamma,  # Focal gamma参数
                ignore_index=-100,
                label_smoothing=label_smoothing
            )
            plan_bc_loss = focal_loss_fn(
                plan_reshaped.view(-1, 9),  # 展平后计算
                action_labels.view(-1)
            )
        else:
            ce_kwargs = {
                'ignore_index': -100,
                'label_smoothing': label_smoothing
            }
            if class_weights is not None:
                ce_kwargs['weight'] = class_weights.to(device)  # 可选类别权重

            plan_bc_loss = F.cross_entropy(
                plan_reshaped.view(-1, 9),
                action_labels.view(-1),
                **ce_kwargs
            )

    total_loss = (
        lm_weight * autoregressive_loss
        + plan_weight * plan_bc_loss
        + pad_weight * pad_loss
        + kl_weight * kl_loss
    )  # 各项加权求和

    loss_dict = {
        'total': total_loss.item(),  # 总损失
        'lm': autoregressive_loss.item(),  # 兼容旧字段
        'autoregressive': autoregressive_loss.item(),  # 自回归损失
        'plan': plan_bc_loss.item(),  # 兼容旧字段
        'plan_bc': plan_bc_loss.item(),  # 行为克隆损失
    }
    if plan_head_type == "act":
        loss_dict.update({
            'pad': pad_loss.item(),  # padding损失
            'kl': kl_loss.item(),  # KL损失
        })
    else:
        loss_dict['action'] = plan_bc_loss.item()  # ONNX模式沿用“action”命名

    return total_loss, loss_dict


def train_worker(rank, world_size, args):
    """分布式训练工作进程 (改进版)"""
    try:
        setup_distributed(rank, world_size)
        device = torch.device(f'cuda:{rank}')
        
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
        
        # 计算类别权重
        class_weights = compute_class_weights(train_dataset, num_classes=9)
        class_weights = class_weights.to(device)
        
        if rank == 0:
            print(f"\n{'='*80}")
            print(f"🚀 启动分布式训练，使用 {world_size} 张GPU")
            if args.use_focal_loss or args.label_smoothing > 0 or args.balanced_sampling:
                print(f"✨ 已启用改进优化（对标低准确率问题）")
            print(f"{'='*80}\n")
            
            # 🔧 详细的优化配置日志
            print(f"\n🔧 优化配置详情:")
            print(f"   ├─ Focal Loss: {'✅ 启用' if args.use_focal_loss else '❌ 未启用'}")
            if args.use_focal_loss:
                print(f"   │  └─ Gamma: {args.gamma}")
            print(f"   ├─ 标签平滑: {'✅ 启用 (α={args.label_smoothing})' if args.label_smoothing > 0 else '❌ 未启用'}")
            print(f"   ├─ 平衡采样: {'✅ 启用' if args.balanced_sampling else '❌ 未启用'}")
            print(f"   ├─ 加权CE Loss: {'✅ 启用（类别权重已计算）' if class_weights is not None else '❌ 未启用'}")
            print(f"   └─ LM权重: {args.lm_weight}, Plan权重: {args.plan_weight}")
            if args.plan_head_type == "act":
                print(f"   └─ 已启用 ACT Plan Head (KL={args.kl_weight}, Pad={args.pad_weight})")

        # 创建数据加载器
        if args.balanced_sampling and world_size == 1:
            # 单GPU时使用加权采样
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
            print(f"训练集: {len(train_dataset)} 样本")
            print(f"验证集: {len(val_dataset)} 样本")
            print(f"每GPU Batch: {args.batch_size}")
            print(f"总有效Batch: {args.batch_size * args.gradient_accumulation * world_size}")
            print()
        
        # 创建模型
        model = create_commaai_gpt2_model(
            vocab_size=args.vocab_size,
            n_embd=args.n_embd,
            n_layer=args.n_layer,
            lm_head_vocab_size=args.lm_vocab_size,
            plan_dim=args.plan_dim,
            n_positions=args.n_positions,
            pretrained_gpt2=None,
            debug_mode=True,
            plan_head_type=args.plan_head_type,
            act_horizon=args.act_horizon,
            act_action_dim=args.act_action_dim,
            act_latent_dim=args.act_latent_dim,
            act_decoder_layers=args.act_decoder_layers,
            act_decoder_heads=args.act_decoder_heads,
            act_dropout=args.act_dropout,
        )
        
        model = model.to(device)
        
        # 优化器
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01
        )
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs * len(train_loader) // args.gradient_accumulation
        )
        
        # 初始化checkpoint恢复信息
        best_val_loss = float('inf')
        start_epoch = 1
        global_step = 0

        if args.resume:
            resume_info = load_checkpoint(
                args.resume,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                rank=rank,
            )
            start_epoch = resume_info['start_epoch']
            global_step = resume_info['global_step']
            best_val_loss = resume_info['best_val_loss']

        # DDP包装
        model = DDP(model, device_ids=[rank], find_unused_parameters=False)
        
        if rank == 0:
            print("✅ 模型、优化器、调度器已准备就绪\n")
        
        # TensorBoard
        writer = None
        if rank == 0:
            log_dir = Path('logs/comma_style_improved') / time.strftime('%Y%m%d-%H%M%S')
            writer = SummaryWriter(log_dir)
        
        # 训练循环
        for epoch in range(start_epoch, args.epochs + 1):
            if hasattr(train_sampler, 'set_epoch'):
                train_sampler.set_epoch(epoch)
            
            # 训练
            model.train()
            epoch_loss = 0.0
            plan_loss_sum = 0.0
            kl_loss_sum = 0.0
            pad_loss_sum = 0.0
            pad_correct_sum = 0.0
            pad_total_sum = 0.0
            optimizer.zero_grad()
            
            if rank == 0:
                pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
            else:
                pbar = train_loader
            
            for batch_idx, batch in enumerate(pbar):
                input_ids = batch['input_ids'].to(device)
                action_labels = batch['action_labels'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                # 前向传播
                outputs = model(
                    input_ids,
                    attention_mask,
                    action_labels,
                    return_dict=True,
                )  # 返回dict便于后续loss/调试
                logits = outputs['logits']
                plan = outputs['plan']

                # 计算改进的loss
                lm_labels = input_ids if args.lm_weight > 0 else None
                loss, loss_dict = compute_loss(
                    outputs,
                    action_labels,
                    plan_head_type=args.plan_head_type,
                    lm_labels=lm_labels,
                    lm_weight=args.lm_weight,
                    plan_weight=args.plan_weight,
                    kl_weight=args.kl_weight,
                    pad_weight=args.pad_weight,
                    class_weights=class_weights,
                    use_focal_loss=args.use_focal_loss,
                    gamma=args.gamma,
                    label_smoothing=args.label_smoothing,
                    device=device,
                )
                plan_loss_sum += loss_dict['plan_bc']
                if args.plan_head_type == "act":
                    kl_value = loss_dict.get('kl', 0.0)
                    pad_value = loss_dict.get('pad', 0.0)
                    kl_loss_sum += kl_value
                    pad_loss_sum += pad_value
                    pad_targets = (action_labels != -100)
                    pad_probs = torch.sigmoid(outputs['plan_pad_logits'])
                    pad_pred = (pad_probs > 0.5)
                    pad_correct_sum += (pad_pred == pad_targets).float().sum().item()
                    pad_total_sum += pad_targets.numel()

                    debug_metrics = outputs.get('plan_debug_metrics')
                    if debug_metrics:
                        if rank == 0 and writer is not None:
                            writer.add_scalar('train/act_query_offdiag', debug_metrics['query_offdiag'], global_step)
                            writer.add_scalar('train/act_memory_offdiag', debug_metrics['memory_offdiag'], global_step)
                            writer.add_scalar('train/act_unique_ratio', debug_metrics['unique_ratio'], global_step)

                    if rank == 0 and (global_step == 0 or global_step % 200 == 0) and batch_idx == 0:
                        mask_mismatch = ((action_labels == -100) != (~pad_targets)).any().item()
                        valid_counts = pad_targets.sum(dim=1).float().mean().item()
                        plan_actions = outputs['plan_actions']
                        first_step_probs = torch.softmax(plan_actions[:, 0, :], dim=-1)
                        avg_first_step = first_step_probs.mean(dim=0).detach().cpu()
                        print("\n🔍 ACT调试: mask 与 one-hot 对齐检查")
                        print(f"   ├─ mask是否存在不一致: {'是' if mask_mismatch else '否'}")
                        print(f"   ├─ 每样本有效动作步数(均值): {valid_counts:.2f} / {plan_actions.size(1)}")
                        print("   └─ 第一时间步平均概率分布 (%):")
                        for cls_idx, prob in enumerate(avg_first_step):
                            print(f"      类别 {cls_idx}: {prob.item() * 100:.2f}%")
                        log_prediction_debug(
                            plan_actions,
                            action_labels,
                            pad_mask=pad_targets,
                            horizon=plan_actions.size(1),
                            global_step=global_step,
                            rank=rank,
                        )

                loss = loss / args.gradient_accumulation
                loss.backward()
                
                # 梯度累积
                if (batch_idx + 1) % args.gradient_accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1  # ✅ 增加全局步数
                    
                    if rank == 0 and writer is not None:
                        writer.add_scalar('train/loss_total', loss_dict['total'], global_step)
                        writer.add_scalar('train/loss_autoregressive', loss_dict['autoregressive'], global_step)
                        writer.add_scalar('train/loss_plan_bc', loss_dict['plan_bc'], global_step)
                        if args.plan_head_type == "act":
                            writer.add_scalar('train/loss_kl', loss_dict.get('kl', 0.0), global_step)
                            writer.add_scalar('train/loss_pad', loss_dict.get('pad', 0.0), global_step)
                            batch_pad_total = pad_targets.numel()
                            batch_pad_acc = (pad_pred == pad_targets).float().sum().item() / max(1, batch_pad_total)
                            writer.add_scalar('train/pad_accuracy', batch_pad_acc, global_step)
                            if debug_metrics:
                                writer.add_scalar('train/act_query_offdiag', debug_metrics['query_offdiag'], global_step)
                                writer.add_scalar('train/act_memory_offdiag', debug_metrics['memory_offdiag'], global_step)
                                writer.add_scalar('train/act_unique_ratio', debug_metrics['unique_ratio'], global_step)
                        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)
                        
                        # 每100个mini-batch打印详细日志
                        if (batch_idx + 1) % 100 == 0 or (batch_idx == 0 and global_step == 0):
                            print(f"\n📊 Step {global_step} - Loss详细:")
                            print(f"   Total: {loss_dict['total']:.4f}")
                            print(f"   Autoregressive Loss: {loss_dict['autoregressive']:.4f} × {args.lm_weight}")
                            print(f"   Plan BC Loss: {loss_dict['plan_bc']:.4f} × {args.plan_weight}")
                            print(f"   LR: {optimizer.param_groups[0]['lr']:.2e}")
                            if args.use_focal_loss:
                                print(f"   📌 使用Focal Loss (γ={args.gamma})")
                            if args.label_smoothing > 0:
                                print(f"   📌 标签平滑: α={args.label_smoothing}")
                            if args.plan_head_type == "act":
                                print(f"   📌 KL Loss: {loss_dict.get('kl', 0.0):.4f} × {args.kl_weight}")
                                print(f"   📌 Pad Loss: {loss_dict.get('pad', 0.0):.4f} × {args.pad_weight}")
                                print(f"   📌 Pad Accuracy: {batch_pad_acc * 100:.2f}%")
                                log_prediction_debug(
                                    outputs['plan_actions'],
                                    action_labels,
                                    pad_mask=pad_targets,
                                    horizon=outputs['plan_actions'].size(1),
                                    global_step=global_step,
                                    rank=rank,
                                )

                        # 打印调试信息
                        #log_prediction_debug(plan, action_labels, epoch, rank=rank)
                
                epoch_loss += loss.item() * args.gradient_accumulation
                
                if rank == 0 and hasattr(pbar, 'set_postfix'):
                    pbar.set_postfix({
                        'loss': f'{loss_dict["total"]:.4f}',
                        'plan_bc': f'{loss_dict["plan_bc"]:.4f}',
                        **(
                            {
                                'kl': f'{loss_dict.get("kl", 0.0):.4f}',
                                'pad_loss': f'{loss_dict.get("pad", 0.0):.4f}',
                                'pad_acc': f'{(pad_correct_sum / max(1, pad_total_sum)) * 100:.2f}%'
                            }
                            if args.plan_head_type == "act" and pad_total_sum > 0
                            else {}
                        ),
                    })
            
            if rank == 0 and args.plan_head_type == "act" and pad_total_sum > 0:
                avg_pad_acc = pad_correct_sum / pad_total_sum
                avg_kl = kl_loss_sum / max(1e-6, len(train_loader))
                avg_pad_loss = pad_loss_sum / max(1e-6, len(train_loader))
                print(f"\n📈 Epoch {epoch} 训练汇总 (ACT):")
                print(f"   ├─ 平均Plan BC Loss: {plan_loss_sum / max(1e-6, len(train_loader)):.4f}")
                print(f"   ├─ 平均KL Loss: {avg_kl:.4f}")
                print(f"   ├─ 平均Pad Loss: {avg_pad_loss:.4f}")
                print(f"   └─ 平均Pad Accuracy: {avg_pad_acc * 100:.2f}%")

            # 验证
            model.eval()
            val_loss = 0.0
            val_action_loss = 0.0
            val_pad_loss = 0.0
            val_kl_loss = 0.0
            num_batches = 0
            correct_predictions = 0
            total_predictions = 0
            pred_distribution = torch.zeros(9, device=device)
            true_distribution = torch.zeros(9, device=device)
            val_pad_correct = 0.0
            val_pad_total = 0.0
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    action_labels = batch['action_labels'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    
                    outputs = model(
                        input_ids,
                        attention_mask,
                        action_labels,
                        return_dict=True,
                    )
                    logits = outputs['logits']
                    
                    lm_labels = input_ids if args.lm_weight > 0 else None
                    loss, loss_dict = compute_loss(
                        outputs,
                        action_labels,
                        plan_head_type=args.plan_head_type,
                        lm_labels=lm_labels,
                        lm_weight=args.lm_weight,
                        plan_weight=args.plan_weight,
                        kl_weight=args.kl_weight,
                        pad_weight=args.pad_weight,
                        class_weights=class_weights,
                        use_focal_loss=args.use_focal_loss,
                        gamma=args.gamma,
                        label_smoothing=args.label_smoothing,
                        device=device,
                    )
                    
                    val_loss += loss_dict['total']
                    val_action_loss += loss_dict['plan_bc']
                    if args.plan_head_type == "act":
                        val_pad_loss += loss_dict.get('pad', 0.0)
                        val_kl_loss += loss_dict.get('kl', 0.0)
                        pad_targets = (action_labels != -100)
                        pad_probs = torch.sigmoid(outputs['plan_pad_logits'])
                        pad_pred = (pad_probs > 0.5)
                        val_pad_correct += (pad_pred == pad_targets).float().sum().item()
                        val_pad_total += pad_targets.numel()
                        debug_metrics = outputs.get('plan_debug_metrics')
                        if debug_metrics:
                            if rank == 0 and writer is not None:
                                writer.add_scalar('val/act_query_offdiag', debug_metrics['query_offdiag'], global_step)
                                writer.add_scalar('val/act_memory_offdiag', debug_metrics['memory_offdiag'], global_step)
                                writer.add_scalar('val/act_unique_ratio', debug_metrics['unique_ratio'], global_step)
                    num_batches += 1
                    
                    # 计算准确率
                    plan = outputs['plan']
                    plan_reshaped = plan.view(-1, 16, 9)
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
            
            # 收集所有进程的指标
            val_loss_tensor = torch.tensor(val_loss, device=device)
            val_action_loss_tensor = torch.tensor(val_action_loss, device=device)
            num_batches_tensor = torch.tensor(num_batches, device=device)
            correct_tensor = torch.tensor(correct_predictions, device=device)
            total_tensor = torch.tensor(total_predictions, device=device)
            val_pad_loss_tensor = torch.tensor(val_pad_loss, device=device)
            val_kl_loss_tensor = torch.tensor(val_kl_loss, device=device)
            val_pad_correct_tensor = torch.tensor(val_pad_correct, device=device)
            val_pad_total_tensor = torch.tensor(val_pad_total, device=device)
            
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_action_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(pred_distribution, op=dist.ReduceOp.SUM)
            dist.all_reduce(true_distribution, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_pad_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_kl_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_pad_correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_pad_total_tensor, op=dist.ReduceOp.SUM)
            
            val_loss = val_loss_tensor.item() / num_batches_tensor.item()
            val_action_loss = val_action_loss_tensor.item() / num_batches_tensor.item()
            accuracy = correct_tensor.item() / max(1, total_tensor.item())
            val_pad_loss_avg = (val_pad_loss_tensor.item() / num_batches_tensor.item()) if args.plan_head_type == "act" and num_batches_tensor.item() > 0 else 0.0
            val_kl_loss_avg = (val_kl_loss_tensor.item() / num_batches_tensor.item()) if args.plan_head_type == "act" and num_batches_tensor.item() > 0 else 0.0
            val_pad_accuracy = (val_pad_correct_tensor.item() / max(1, val_pad_total_tensor.item())) if args.plan_head_type == "act" else 0.0
            
            # 计算分布百分比
            pred_dist_pct = pred_distribution / pred_distribution.sum() * 100
            true_dist_pct = true_distribution / true_distribution.sum() * 100
            
            # 记录验证指标
            if rank == 0 and writer is not None:
                writer.add_scalar('val/loss', val_loss, epoch)
                writer.add_scalar('val/action_loss', val_action_loss, epoch)
                writer.add_scalar('val/accuracy', accuracy, epoch)
                if args.plan_head_type == "act":
                    writer.add_scalar('val/loss_pad', val_pad_loss_avg, epoch)
                    writer.add_scalar('val/loss_kl', val_kl_loss_avg, epoch)
                    writer.add_scalar('val/pad_accuracy', val_pad_accuracy, epoch)
                
                for i in range(9):
                    writer.add_scalar(f'val/pred_dist/class_{i}', pred_dist_pct[i].item(), epoch)
                    writer.add_scalar(f'val/true_dist/class_{i}', true_dist_pct[i].item(), epoch)
                
                print(f"\n{'='*80}")
                print(f"📊 Epoch {epoch} 验证结果:")
                print(f"   ├─ 验证损失: {val_loss:.4f}")
                print(f"   ├─ 验证准确率: {accuracy * 100:.2f}%")
                print(f"   ├─ 正确预测: {int(correct_tensor.item())} / {int(total_tensor.item())}")
                if args.plan_head_type == "act":
                    print(f"   ├─ 验证KL Loss: {val_kl_loss_avg:.4f}")
                    print(f"   ├─ 验证Pad Loss: {val_pad_loss_avg:.4f}")
                    print(f"   └─ 验证Pad Accuracy: {val_pad_accuracy * 100:.2f}%")
                
                # 优化配置提醒
                if args.use_focal_loss:
                    print(f"   ├─ 📌 Focal Loss: 已启用")
                if args.label_smoothing > 0:
                    print(f"   ├─ 📌 标签平滑: 已启用 (α={args.label_smoothing})")
                if args.balanced_sampling:
                    print(f"   ├─ 📌 平衡采样: 已启用")
                print(f"   └─ 加权CE Loss: 已启用")
                print(f"{'='*80}\n")
                
                # 打印分布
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
            
            # 保存模型
            if rank == 0:
                checkpoint_dir = Path(args.checkpoint_dir)
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'global_step': 0,
                    'best_val_loss': val_loss,
                    'val_loss': val_loss,
                    'config': {
                        'vocab_size': args.vocab_size,
                        'lm_vocab_size': args.lm_vocab_size,
                        'n_embd': args.n_embd,
                        'n_layer': args.n_layer,
                        'n_head': args.n_head,
                        'n_positions': args.n_positions,
                        'plan_dim': args.plan_dim,
                        'dropout': args.dropout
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
                    torch.save(checkpoint, checkpoint_dir / f'epoch_{epoch}.pt')
                    print(f"💾 保存 epoch {epoch} checkpoint")
                
                print(f"💾 已保存 latest.pt (epoch {epoch}, val_loss: {val_loss:.4f})")
        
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
    parser = argparse.ArgumentParser("改进的Comma.ai风格GPT-2训练")
    
    # 数据和基础参数
    parser.add_argument("--data-dir", required=True, help="数据目录")
    parser.add_argument("--batch-size", type=int, default=4, help="每GPU的Batch size")
    parser.add_argument("--gradient-accumulation", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--epochs", type=int, default=50, help="总训练epochs数")
    parser.add_argument("--lr", type=float, default=1e-5, help="学习率")
    parser.add_argument("--context-len", type=int, default=2607, help="上下文长度")
    
    # 模型配置
    parser.add_argument("--vocab-size", type=int, default=1024, help="输入词表大小")
    parser.add_argument("--lm-vocab-size", type=int, default=1024, help="LM Head词表大小")
    parser.add_argument("--n-embd", type=int, default=768, help="嵌入维度")
    parser.add_argument("--n-layer", type=int, default=12, help="Transformer层数")
    parser.add_argument("--n-head", type=int, default=12, help="注意力头数")
    parser.add_argument("--n-positions", type=int, default=2607, help="序列长度")
    parser.add_argument("--plan-dim", type=int, default=144, help="Plan输出维度")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout比例")
    parser.add_argument("--plan-head-type", type=str, default="onnx", choices=["onnx", "act"], help="Plan Head 类型")
    parser.add_argument("--act-horizon", type=int, default=16, help="ACT 预测步数")
    parser.add_argument("--act-action-dim", type=int, default=9, help="ACT 动作维度")
    parser.add_argument("--act-latent-dim", type=int, default=32, help="ACT 潜变量维度")
    parser.add_argument("--act-decoder-layers", type=int, default=2, help="ACT 解码层数")
    parser.add_argument("--act-decoder-heads", type=int, default=8, help="ACT 解码注意力头数")
    parser.add_argument("--act-dropout", type=float, default=0.1, help="ACT 解码dropout")
    
    # Loss权重
    parser.add_argument("--lm-weight", type=float, default=0.1, help="语言建模loss权重")
    parser.add_argument("--plan-weight", type=float, default=1.0, help="动作预测loss权重")
    parser.add_argument("--kl-weight", type=float, default=0.1, help="ACT KL损失权重")
    parser.add_argument("--pad-weight", type=float, default=0.1, help="ACT padding预测损失权重")
    
    # 改进参数 ✅ 新增
    parser.add_argument("--use-focal-loss", action='store_true', help="使用Focal Loss")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal Loss的gamma参数")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="标签平滑度 (0-1)")
    parser.add_argument("--balanced-sampling", action='store_true', help="使用平衡采样")
    
    # Checkpoint和预训练参数 ✅ 修复兼容性
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/comma_style", help="Checkpoint保存目录")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint路径，用于恢复训练")
    parser.add_argument("--hybrid-weights", type=str, default=None, help="混合权重路径")
    parser.add_argument("--pretrained", type=str, default=None, help="自己的预训练模型路径")
    parser.add_argument("--pretrained-hf", type=str, default=None, help="HuggingFace预训练模型名称")
    
    args = parser.parse_args()
    
    # 🔍 打印所有命令行参数
    print(f"\n{'='*80}")
    print(f"📝 训练脚本参数（来自 training_commaai_style.sh）:")
    print(f"{'='*80}")
    print(f"数据配置:")
    print(f"  - 数据目录: {args.data_dir}")
    print(f"  - 上下文长度: {args.context_len}")
    print(f"\n训练超参数:")
    print(f"  - Batch Size: {args.batch_size} × {args.gradient_accumulation} (梯度累积) = {args.batch_size * args.gradient_accumulation}")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - 学习率: {args.lr}")
    print(f"\n模型配置:")
    print(f"  - 词表大小: {args.vocab_size} → LM Head: {args.lm_vocab_size}")
    print(f"  - 嵌入维度: {args.n_embd}")
    print(f"  - Transformer层: {args.n_layer}, 注意力头: {args.n_head}")
    print(f"  - Dropout: {args.dropout}")
    print(f"  - Plan Head类型: {args.plan_head_type}")
    if args.plan_head_type == "act":
        print(f"    · Horizon: {args.act_horizon}, Action Dim: {args.act_action_dim}")
        print(f"    · Latent Dim: {args.act_latent_dim}, Decoder层: {args.act_decoder_layers}, Heads: {args.act_decoder_heads}")
        print(f"    · Decoder Dropout: {args.act_dropout}")

    print(f"\nLoss权重:")
    print(f"  - LM权重: {args.lm_weight}")
    print(f"  - Plan权重: {args.plan_weight}")
    if args.plan_head_type == "act":
        print(f"  - KL权重: {args.kl_weight}")
        print(f"  - Padding权重: {args.pad_weight}")
    print(f"\n✨ 改进优化参数:")
    print(f"  - Focal Loss: {args.use_focal_loss} (Gamma: {args.gamma if args.use_focal_loss else 'N/A'})")
    print(f"  - 标签平滑: {args.label_smoothing}")
    print(f"  - 平衡采样: {args.balanced_sampling}")
    print(f"\nCheckpoint配置:")
    print(f"  - 保存目录: {args.checkpoint_dir}")
    print(f"  - Resume路径: {args.resume if args.resume else '无'}")
    print(f"  - 混合权重: {args.hybrid_weights if args.hybrid_weights else '无'}")
    print(f"{'='*80}\n")
    
    if not torch.cuda.is_available():
        print("❌ CUDA不可用")
        return
    
    world_size = torch.cuda.device_count()
    print(f"✅ 检测到 {world_size} 张GPU")
    
    # 启动分布式训练
    mp.spawn(
        train_worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )


if __name__ == "__main__":
    main()

