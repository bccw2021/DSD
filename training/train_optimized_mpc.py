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
    """优化的MPC损失函数"""
    
    def __init__(self, use_focal: bool = False, gamma: float = 2.0,
                 label_smoothing: float = 0.1):
        super().__init__()
        self.use_focal = use_focal
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(self, plan_logits: torch.Tensor, action_labels: torch.Tensor) -> dict:
        """计算损失"""
        batch_size = plan_logits.size(0)
        
        # 1. 基础动作预测损失
        plan_reshaped = plan_logits.view(batch_size, 16, 9)
        
        if self.use_focal:
            action_loss = self._focal_loss(plan_reshaped, action_labels)
        else:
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
    
    def _focal_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Focal Loss"""
        ce_loss = F.cross_entropy(
            logits.reshape(-1, 9),
            labels.reshape(-1),
            reduction='none',
            ignore_index=-100,
            label_smoothing=self.label_smoothing
        )
        
        p = torch.exp(-ce_loss)
        focal_weight = (1 - p) ** self.gamma
        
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
            teacher_outputs = self.teacher_model(input_ids, return_dict=True)
            teacher_plan = teacher_outputs['plan']
        
        # 学生模型预测
        student_outputs = self.student_model(input_ids, return_dict=True)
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
        
        # 创建数据加载器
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
        
        # 创建模型
        config = CommaAIGPT2Config()
        
        if args.hybrid_training:
            # 混合训练：需要教师和学生模型
            teacher_model = OptimizedMPCGPT2Model(mode='accurate', config=config)
            student_model = OptimizedMPCGPT2Model(mode='efficient', config=config)
            
            teacher_model = teacher_model.to(device)
            student_model = student_model.to(device)
            
            teacher_model = DDP(teacher_model, device_ids=[rank], find_unused_parameters=False)
            student_model = DDP(student_model, device_ids=[rank], find_unused_parameters=False)
            
            model = student_model
            optimizer = optim.AdamW(student_model.parameters(), lr=args.lr, weight_decay=0.01)
            trainer = HybridMPCTrainer(teacher_model, student_model, optimizer, device)
        else:
            # 标准训练
            model = OptimizedMPCGPT2Model(mode=args.model_mode, config=config)
            model = model.to(device)
            model = DDP(model, device_ids=[rank], find_unused_parameters=False)
            
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            trainer = None
        
        # 损失函数
        loss_fn = OptimizedMPCLoss(
            use_focal=args.use_focal_loss,
            gamma=args.gamma,
            label_smoothing=args.label_smoothing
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
        
        global_step = 0
        best_val_loss = float('inf')
        
        # 训练循环
        for epoch in range(1, args.epochs + 1):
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
                    
                    outputs = model(input_ids, return_dict=True)
                    loss_dict = loss_fn(outputs['plan'], action_labels)
                    loss = loss_dict['total']
                
                loss = loss / args.gradient_accumulation
                loss.backward()
                
                # 梯度累积
                if (batch_idx + 1) % args.gradient_accumulation == 0:
                    is_healthy = grad_monitor.log_gradients(model)
                    if not is_healthy:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    
                    if rank == 0 and writer is not None:
                        writer.add_scalar('train/loss_total', loss_dict['total'], global_step)
                        writer.add_scalar('train/loss_action', loss_dict['action'], global_step)
                        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)
                
                epoch_loss += loss.item() * args.gradient_accumulation
                
                if rank == 0 and hasattr(pbar, 'set_postfix'):
                    pbar.set_postfix({'loss': f"{loss_dict['total']:.4f}"})
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            num_batches = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    action_labels = batch['action_labels'].to(device)
                    
                    outputs = model(input_ids, return_dict=True)
                    loss_dict = loss_fn(outputs['plan'], action_labels)
                    
                    val_loss += loss_dict['total']
                    num_batches += 1
            
            # 同步验证损失
            val_loss_tensor = torch.tensor(val_loss, device=device)
            num_batches_tensor = torch.tensor(num_batches, device=device)
            
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
            
            val_loss = val_loss_tensor.item() / max(1, num_batches_tensor.item())
            
            if rank == 0 and writer is not None:
                writer.add_scalar('val/loss', val_loss, epoch)
                
                print(f"\n📊 Epoch {epoch} 结果:")
                print(f"   验证损失: {val_loss:.4f}")
                print(f"   学习率: {optimizer.param_groups[0]['lr']:.2e}")
                
                # 梯度统计
                grad_summary = grad_monitor.get_summary()
                if grad_summary:
                    print(f"   梯度范数: {grad_summary['mean_norm']:.4f}")
            
            # 保存模型
            if rank == 0:
                checkpoint_dir = Path(args.checkpoint_dir)
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_loss': val_loss,
                }
                
                torch.save(checkpoint, checkpoint_dir / 'latest.pt')
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(checkpoint, checkpoint_dir / 'best.pt')
                    print(f"✅ 保存最佳模型 (val_loss: {val_loss:.4f})")
            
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
    
    # 优化参数
    parser.add_argument("--use-focal-loss", action='store_true')
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    
    # Checkpoint
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/optimized_mpc")
    
    args = parser.parse_args()
    
    if rank := 0:
        print(f"\n{'='*80}")
        print(f"📝 优化的MPC GPT-2 训练配置")
        print(f"{'='*80}\n")
        print(f"数据: {args.data_dir}")
        print(f"模式: {args.model_mode}")
        print(f"混合训练: {args.hybrid_training}")
        print(f"Epochs: {args.epochs}")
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


