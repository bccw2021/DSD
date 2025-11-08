"""
使用ONNX模型进行知识蒸馏的训练脚本 (改进版 - 支持分布式训练)
包含以下特性:
1. 多GPU分布式训练支持 (DDP)
2. 渐进式蒸馏配置
3. 完整的检查点管理
4. TensorBoard监控

参考: train_commaai_style.py 的分布式训练框架

作者: AI Assistant
日期: 2025-11-08
"""

import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from tqdm import tqdm
import numpy as np
import time
import socket
import os

# 添加路径
import sys
sys.path.insert(0, str(Path(__file__).parent))

from models.gpt2_optimized_mpc import create_optimized_model, CommaAIGPT2Config
from models.onnx_distillation import DistillationTrainer, DistillationLoss
from data.dataset import RoamTrajectoryDataset


# 动作名称映射
ACTION_NAMES = ['W+D', 'W', 'W+A', 'D', '-', 'A', 'S+D', 'S', 'S+A']


def log_prediction_analysis(plan, action_labels, epoch, rank=0):
    """
    打印详细的预测分析日志
    
    Args:
        plan: [batch, 144] Plan输出
        action_labels: [batch, 16] 动作标签
        epoch: 当前epoch
        rank: GPU rank
    """
    if rank != 0:
        return
    
    batch_size = plan.size(0)
    plan_reshaped = plan.view(batch_size, 16, 9)  # [batch, 16, 9]
    
    # 使用第一个样本进行分析
    sample_idx = 0
    sample_plan = plan_reshaped[sample_idx]  # [16, 9]
    sample_labels = action_labels[sample_idx]  # [16]
    
    # 计算预测和置信度
    probs = torch.nn.functional.softmax(sample_plan, dim=-1)  # [16, 9]
    predictions = torch.argmax(sample_plan, dim=-1)  # [16]
    confidences = probs.max(dim=-1)[0]  # [16] 最大概率值
    
    # 计算准确率
    mask = sample_labels != -100
    valid_predictions = predictions[mask]
    valid_labels = sample_labels[mask]
    correct = (valid_predictions == valid_labels).sum().item()
    total = valid_labels.numel()
    accuracy = (correct / total * 100) if total > 0 else 0
    
    # 打印预测详情
    print(f"\n🔍 Epoch {epoch} 预测分析")
    print(f"   📊 预测准确率: {correct}/{total} ({accuracy:.1f}%)")
    print(f"\n   预测 vs 标签对比:")
    print(f"   时间步  预测    标签    正确?   置信度")
    
    for t in range(16):
        if sample_labels[t] == -100:
            continue
        
        pred_action = predictions[t].item()
        true_action = sample_labels[t].item()
        confidence = confidences[t].item()
        is_correct = "✓" if pred_action == true_action else "✗"
        
        pred_name = ACTION_NAMES[pred_action] if pred_action < 9 else f"Act{pred_action}"
        true_name = ACTION_NAMES[true_action] if true_action < 9 else f"Act{true_action}"
        
        print(f"      {t:2d}     {pred_name:4s}    {true_name:4s}    {is_correct}      {confidence:.3f}")
    
    print()
    
    # 计算分布统计
    dist_pred = torch.zeros(9, device=plan.device)
    dist_true = torch.zeros(9, device=plan.device)
    
    for t in range(16):
        if sample_labels[t] != -100:
            dist_true[sample_labels[t].item()] += 1
            dist_pred[predictions[t].item()] += 1
    
    dist_true_pct = dist_true / (dist_true.sum() + 1e-8) * 100
    dist_pred_pct = dist_pred / (dist_pred.sum() + 1e-8) * 100
    
    print(f"   📊 动作分布统计:")
    print(f"   类别    真实      预测      差异")
    print(f"   " + "-" * 40)
    for i in range(9):
        diff = dist_pred_pct[i].item() - dist_true_pct[i].item()
        diff_sign = "+" if diff > 0 else ""
        print(f"   {i}      {dist_true_pct[i].item():6.2f}%  {dist_pred_pct[i].item():6.2f}%  {diff_sign}{diff:.2f}%")
    print()


class ProgressiveDistillationConfig:
    """渐进式蒸馏配置"""
    
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs
    
    def get_params(self, epoch):
        """根据训练进度返回蒸馏参数"""
        progress = epoch / self.total_epochs
        
        # 阶段1: 初期(0-33%) - 高温度，高蒸馏权重
        if progress < 0.33:
            temperature = 5.0
            alpha = 0.8  # 80% 蒸馏损失
            stage = "早期学习"
        
        # 阶段2: 中期(33-67%) - 中等温度，平衡
        elif progress < 0.67:
            temperature = 4.0
            alpha = 0.6  # 60% 蒸馏损失
            stage = "过渡阶段"
        
        # 阶段3: 后期(67-100%) - 低温度，低蒸馏权重
        else:
            temperature = 2.0
            alpha = 0.4  # 40% 蒸馏损失
            stage = "任务精调"
        
        return temperature, alpha, stage


class DistillationMetrics:
    """蒸馏训练指标跟踪"""
    
    def __init__(self):
        self.kl_losses = []
        self.ce_losses = []
        self.total_losses = []
    
    def update(self, loss_dict):
        """更新指标"""
        self.kl_losses.append(loss_dict['kl_loss'])
        self.ce_losses.append(loss_dict['ce_loss'])
        self.total_losses.append(loss_dict['total'])
    
    def get_summary(self):
        """获取统计摘要"""
        return {
            'kl_loss_avg': np.mean(self.kl_losses[-100:]) if self.kl_losses else 0,
            'ce_loss_avg': np.mean(self.ce_losses[-100:]) if self.ce_losses else 0,
            'total_loss_avg': np.mean(self.total_losses[-100:]) if self.total_losses else 0,
        }


def setup_distributed(rank, world_size):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world_size)


def cleanup_distributed():
    """清理分布式环境"""
    dist.destroy_process_group()


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, rank=0):
    """
    加载checkpoint
    
    Returns:
        dict: 包含 start_epoch, best_val_loss
    """
    if rank == 0:
        print(f"\n📂 加载checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # 加载模型权重
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # 加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # 加载scheduler状态
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    # 提取训练状态
    start_epoch = checkpoint.get('epoch', 0) + 1
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    
    if rank == 0:
        print(f"✅ Checkpoint加载成功")
        print(f"   - 从epoch {start_epoch} 继续训练")
        print(f"   - 最佳验证损失: {best_val_loss:.4f}")
    
    return {
        'start_epoch': start_epoch,
        'best_val_loss': best_val_loss
    }


def train_worker(rank, world_size, args):
    """分布式训练工作进程"""
    try:
        setup_distributed(rank, world_size)
        device = torch.device(f'cuda:{rank}')
        
        if rank == 0:
            print(f"\n{'='*80}")
            print(f"🚀 启动分布式知识蒸馏训练，使用 {world_size} 张GPU")
            print(f"{'='*80}\n")
        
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
        
        # 创建分布式采样器
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=2,
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            sampler=val_sampler,
            num_workers=2,
            pin_memory=True,
            drop_last=True
        )
        
        if rank == 0:
            print(f"📊 训练数据集: {len(train_dataset)} 样本")
            print(f"📊 验证数据集: {len(val_dataset)} 样本")
            print(f"📊 每GPU Batch: {args.batch_size}")
            print(f"📊 总Batch: {args.batch_size * world_size}\n")
        
        # 创建学生模型
        if rank == 0:
            print(f"📚 创建学生模型 (模式: {args.model_mode})...")
        
        config = CommaAIGPT2Config()
        student_model = create_optimized_model(mode=args.model_mode, config=config)
        student_model = student_model.to(device)
        
        if rank == 0:
            num_params = sum(p.numel() for p in student_model.parameters())
            print(f"✅ 学生模型创建完成")
            print(f"   参数量: {num_params / 1e6:.1f}M\n")
        
        # 创建优化器
        optimizer = torch.optim.AdamW(
            student_model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01
        )
        
        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs * len(train_loader)
        )
        
        # DDP包装
        student_model = DDP(student_model, device_ids=[rank], find_unused_parameters=False)
        
        if rank == 0:
            print(f"✅ 模型已用DDP包装\n")
        
        # 创建蒸馏训练器
        if rank == 0:
            print(f"🎓 创建蒸馏训练器...")
        
        trainer = DistillationTrainer(
            student_model=student_model.module,  # 传递原始模型
            teacher_onnx_path=args.teacher_onnx_path,
            device=device,
            temperature=args.temperature,
            alpha=args.alpha
        )
        
        if rank == 0:
            print(f"✅ 蒸馏训练器创建完成\n")
        
        # 初始化最佳验证损失
        best_val_loss = float('inf')
        
        # TensorBoard
        writer = None
        if rank == 0:
            log_dir = Path('logs/distilled') / time.strftime('%Y%m%d-%H%M%S')
            writer = SummaryWriter(log_dir)
            print(f"📊 TensorBoard日志: {log_dir}\n")
        
        # 初始化全局步数
        global_step = 0
        
        # 检查点恢复
        start_epoch = 0
        if args.resume:
            checkpoint_info = load_checkpoint(
                args.resume,
                student_model.module,
                optimizer,
                scheduler,
                rank=rank
            )
            start_epoch = checkpoint_info['start_epoch']
            best_val_loss = checkpoint_info['best_val_loss']
        
        # 渐进式蒸馏配置
        config_progressive = ProgressiveDistillationConfig(args.epochs)
        metrics = DistillationMetrics()
        
        # 创建检查点目录
        checkpoint_dir = Path(args.checkpoint_dir)
        if rank == 0:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练循环
        if rank == 0:
            print(f"🚀 开始蒸馏训练 ({args.epochs} epochs)...")
            print("="*80 + "\n")
        
        for epoch in range(start_epoch, args.epochs):
            # 设置sampler的epoch
            train_sampler.set_epoch(epoch)
            
            # 如果启用渐进式蒸馏，更新参数
            if args.progressive:
                temperature, alpha, stage = config_progressive.get_params(epoch)
                
                # 重新创建蒸馏损失函数
                trainer.distillation_loss = DistillationLoss(temperature, alpha)
                
                if rank == 0:
                    print(f"📍 Epoch {epoch+1}/{args.epochs} - {stage}")
                    print(f"   温度: {temperature:.1f}, 蒸馏权重: {alpha:.1f}")
            else:
                if rank == 0:
                    print(f"📍 Epoch {epoch+1}/{args.epochs}")
            
            # 训练阶段
            student_model.train()
            train_losses = []
            epoch_loss = 0.0
            
            if rank == 0:
                pbar = tqdm(train_loader, desc="训练")
            else:
                pbar = train_loader
            
            for batch_idx, batch in enumerate(pbar):
                input_ids = batch['input_ids'].to(device)
                action_labels = batch['action_labels'].to(device)
                
                # 蒸馏训练步骤
                loss_dict = trainer.train_step(
                    input_ids=input_ids,
                    action_labels=action_labels,
                    optimizer=optimizer
                )
                
                # 记录指标
                metrics.update(loss_dict)
                train_losses.append(loss_dict['total'])
                epoch_loss += loss_dict['total']
                global_step += 1
                
                # TensorBoard记录
                if rank == 0 and writer is not None and global_step % 100 == 0:
                    writer.add_scalar('train/loss_total', loss_dict['total'], global_step)
                    writer.add_scalar('train/kl_loss', loss_dict['kl_loss'], global_step)
                    writer.add_scalar('train/ce_loss', loss_dict['ce_loss'], global_step)
                    writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)
                    
                    # 每100步打印详细日志
                    if global_step % 100 == 0:
                        print(f"\n📊 Step {global_step} - Loss详细:")
                        print(f"   总损失: {loss_dict['total']:.4f}")
                        print(f"   KL损失: {loss_dict['kl_loss']:.4f}")
                        print(f"   CE损失: {loss_dict['ce_loss']:.4f}")
                        print(f"   学习率: {optimizer.param_groups[0]['lr']:.2e}")
                        
                        # 每500步打印预测分析
                        if global_step % 100 == 0:
                            # 获取当前batch的plan进行分析
                            with torch.no_grad():
                                if isinstance(student_model, DDP):
                                    outputs = student_model.module(input_ids, return_dict=True)
                                else:
                                    outputs = student_model(input_ids, return_dict=True)
                                plan = outputs['plan']
                                log_prediction_analysis(plan, action_labels, f"{epoch+1}(step{global_step})", rank=rank)
                
                # 更新进度条
                if rank == 0 and hasattr(pbar, 'set_postfix'):
                    pbar.set_postfix({
                        'loss': f"{loss_dict['total']:.4f}",
                        'kl': f"{loss_dict['kl_loss']:.4f}",
                        'ce': f"{loss_dict['ce_loss']:.4f}"
                    })
                
                # 学习率调整
                scheduler.step()
            
            # 计算平均训练损失
            avg_train_loss = np.mean(train_losses) if train_losses else 0
            
            # 验证阶段
            if (epoch + 1) % args.val_interval == 0:
                if rank == 0:
                    print("\n🔍 验证中...")
                
                student_model.eval()
                val_losses = []
                first_batch_plan = None
                first_batch_labels = None
                
                with torch.no_grad():
                    for batch_idx, batch in enumerate(val_loader):
                        input_ids = batch['input_ids'].to(device)
                        action_labels = batch['action_labels'].to(device)
                        
                        # 获取学生模型的plan输出
                        if isinstance(student_model, DDP):
                            outputs = student_model.module(input_ids, return_dict=True)
                        else:
                            outputs = student_model(input_ids, return_dict=True)
                        
                        # 计算简单的CE损失用于验证
                        plan = outputs['plan']
                        plan_reshaped = plan.view(-1, 16, 9)
                        
                        loss = nn.functional.cross_entropy(
                            plan_reshaped.reshape(-1, 9),
                            action_labels.reshape(-1),
                            ignore_index=-100
                        )
                        val_losses.append(loss.item())
                        
                        # 保存第一个batch用于分析
                        if batch_idx == 0:
                            first_batch_plan = plan
                            first_batch_labels = action_labels
                
                avg_val_loss = np.mean(val_losses) if val_losses else 0
                
                if rank == 0:
                    print(f"   训练损失: {avg_train_loss:.4f}")
                    print(f"   验证损失: {avg_val_loss:.4f}")
                    
                    # 打印预测分析日志
                    if first_batch_plan is not None and first_batch_labels is not None:
                        log_prediction_analysis(first_batch_plan, first_batch_labels, epoch + 1, rank=rank)
                    
                    # TensorBoard记录
                    if writer is not None:
                        writer.add_scalar('val/loss', avg_val_loss, epoch)
                        writer.add_scalar('train_avg/epoch_loss', avg_train_loss, epoch)
                    
                    # 保存最佳模型
                    is_best = avg_val_loss < best_val_loss
                    if is_best:
                        best_val_loss = avg_val_loss
                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': student_model.module.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'best_val_loss': best_val_loss,
                            'val_loss': avg_val_loss,
                            'global_step': global_step,
                        }
                        best_checkpoint = checkpoint_dir / 'best.pt'
                        torch.save(checkpoint, best_checkpoint)
                        torch.save(student_model.module.state_dict(), checkpoint_dir / 'pytorch_model.bin')
                        print(f"   ✅ 保存最佳模型: {best_checkpoint}")
                        print(f"   ✅ 保存模型权重: {checkpoint_dir / 'pytorch_model.bin'}")
            
            # 定期保存检查点
            if rank == 0 and (epoch + 1) % args.checkpoint_interval == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': student_model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_loss': best_val_loss,
                    'val_loss': avg_val_loss if (epoch + 1) % args.val_interval == 0 else 0,
                    'global_step': global_step,
                }
                checkpoint_path = checkpoint_dir / f'epoch_{epoch+1:03d}.pt'
                torch.save(checkpoint, checkpoint_path)
                print(f"✅ 保存检查点: {checkpoint_path}")
            
            # 每个epoch保存最新模型
            if rank == 0:
                latest_checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': student_model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_loss': best_val_loss,
                    'global_step': global_step,
                }
                latest_path = checkpoint_dir / 'latest.pt'
                torch.save(latest_checkpoint, latest_path)
                print(f"💾 已保存 latest.pt (epoch {epoch+1}, step {global_step})")
            
            # 打印阶段摘要
            summary = metrics.get_summary()
            if rank == 0:
                print(f"\n📊 阶段摘要 (最近100个batch平均):")
                print(f"   KL损失: {summary['kl_loss_avg']:.4f}")
                print(f"   CE损失: {summary['ce_loss_avg']:.4f}")
                print(f"   总损失: {summary['total_loss_avg']:.4f}")
        
        # 训练完成
        if rank == 0:
            print("\n" + "="*80)
            print("✅ 蒸馏训练完成!")
            print("="*80)
            
            # 保存最终模型
            checkpoint = {
                'epoch': args.epochs - 1,
                'model_state_dict': student_model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'global_step': global_step,
            }
            final_path = checkpoint_dir / 'final.pt'
            torch.save(checkpoint, final_path)
            torch.save(student_model.module.state_dict(), checkpoint_dir / 'pytorch_model_final.bin')
            print(f"\n✅ 保存最终模型: {final_path}")
            print(f"✅ 保存最终权重: {checkpoint_dir / 'pytorch_model_final.bin'}")
            
            print(f"\n📁 所有检查点已保存到: {checkpoint_dir}")
            print(f"   最佳模型: {checkpoint_dir / 'best.pt'}")
            print(f"   最终模型: {final_path}")
            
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
    """主函数"""
    parser = argparse.ArgumentParser(
        description='使用ONNX模型进行知识蒸馏的分布式训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例使用:

# 基础蒸馏训练 (单GPU)
python train_with_distillation.py --data-dir ./data

# 多GPU分布式训练 (自动检测GPU数)
python train_with_distillation.py --data-dir ./data

# 使用渐进式蒸馏
python train_with_distillation.py --data-dir ./data --progressive

# 自定义参数
python train_with_distillation.py \
    --data-dir ./data \
    --model-mode balanced \
    --temperature 4.0 \
    --alpha 0.7 \
    --epochs 200 \
    --batch-size 4 \
    --progressive

# 从检查点继续训练
python train_with_distillation.py \
    --data-dir ./data \
    --resume checkpoints/distilled/epoch_050.pt
        """
    )
    
    # 数据和模型
    parser.add_argument('--data-dir', type=str, required=True,
                        help='训练数据目录')
    parser.add_argument('--teacher-onnx-path', type=str,
                        default='../models/gpt2.onnx',
                        help='ONNX教师模型路径')
    parser.add_argument('--model-mode', type=str, default='balanced',
                        choices=['efficient', 'accurate', 'balanced'],
                        help='学生模型模式')
    
    # 蒸馏参数
    parser.add_argument('--temperature', type=float, default=4.0,
                        help='蒸馏温度 (1-10)')
    parser.add_argument('--alpha', type=float, default=0.7,
                        help='KL损失权重 (0-1)')
    parser.add_argument('--progressive', action='store_true',
                        help='启用渐进式蒸馏')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='每GPU的Batch大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='初始学习率')
    parser.add_argument('--context-len', type=int, default=2607,
                        help='上下文长度')
    
    # 检查点
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints/distilled',
                        help='检查点保存目录')
    parser.add_argument('--checkpoint-interval', type=int, default=10,
                        help='检查点保存间隔 (epochs)')
    parser.add_argument('--val-interval', type=int, default=5,
                        help='验证间隔 (epochs)')
    parser.add_argument('--resume', type=str, default=None,
                        help='检查点路径，用于恢复训练')
    
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("❌ CUDA不可用，请在GPU环境下运行")
        return
    
    world_size = torch.cuda.device_count()
    print(f"\n{'='*80}")
    print(f"✅ 检测到 {world_size} 张GPU")
    print(f"{'='*80}\n")
    
    if world_size == 1:
        # 单GPU模式
        device = torch.device('cuda:0')
        print("运行模式: 单GPU\n")
        
        # 单GPU训练 (模拟分布式接口)
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'
        dist.init_process_group('nccl', rank=0, world_size=1)
        
        try:
            train_worker(0, 1, args)
        finally:
            dist.destroy_process_group()
    else:
        # 多GPU模式
        print(f"运行模式: 多GPU分布式训练\n")
        
        # 启动分布式训练
        mp.spawn(
            train_worker,
            args=(world_size, args),
            nprocs=world_size,
            join=True
        )


if __name__ == '__main__':
    main()

