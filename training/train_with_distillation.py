"""
使用ONNX模型进行知识蒸馏的训练脚本
演示如何在实际训练中使用蒸馏

作者: AI Assistant
日期: 2025-11-08
"""

import argparse
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
import numpy as np

# 添加路径
import sys
sys.path.insert(0, str(Path(__file__).parent))

from models.gpt2_optimized_mpc import create_optimized_model, CommaAIGPT2Config
from models.onnx_distillation import DistillationTrainer, DistillationLoss
from data.dataset import create_dataloaders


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
            'kl_loss_avg': np.mean(self.kl_losses[-100:]),  # 最近100个batch
            'ce_loss_avg': np.mean(self.ce_losses[-100:]),
            'total_loss_avg': np.mean(self.total_losses[-100:]),
        }


def train_with_distillation(args):
    """
    使用知识蒸馏进行训练
    
    Args:
        args: 命令行参数
    """
    print("\n" + "="*80)
    print("🎓 知识蒸馏训练")
    print("="*80)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n📱 设备: {device}")
    
    # 检查ONNX模型
    onnx_path = args.teacher_onnx_path
    if not Path(onnx_path).exists():
        print(f"\n❌ ONNX模型不存在: {onnx_path}")
        print("请提供有效的ONNX模型路径")
        return
    
    print(f"✅ ONNX模型已准备: {onnx_path}")
    
    # 创建模型
    print(f"\n📚 创建学生模型...")
    config = CommaAIGPT2Config()
    student_model = create_optimized_model(mode=args.model_mode, config=config)
    student_model = student_model.to(device)
    print(f"✅ 学生模型创建完成 (模式: {args.model_mode})")
    
    # 计算参数量
    num_params = sum(p.numel() for p in student_model.parameters())
    print(f"   参数量: {num_params / 1e6:.1f}M")
    
    # 创建蒸馏训练器
    print(f"\n🎓 创建蒸馏训练器...")
    trainer = DistillationTrainer(
        student_model=student_model,
        teacher_onnx_path=onnx_path,
        device=device,
        temperature=args.temperature,
        alpha=args.alpha
    )
    print(f"✅ 蒸馏训练器创建完成")
    
    # 加载数据
    print(f"\n📊 加载数据...")
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=False
    )
    print(f"✅ 数据加载完成")
    print(f"   训练样本: {len(train_loader) * args.batch_size}")
    print(f"   验证样本: {len(val_loader) * args.batch_size}")
    
    # 创建优化器
    optimizer = torch.optim.Adam(
        student_model.parameters(),
        lr=args.lr
    )
    
    # 学习率调度器（可选）
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )
    
    # 渐进式蒸馏配置
    config_progressive = ProgressiveDistillationConfig(args.epochs)
    metrics = DistillationMetrics()
    
    # 创建检查点目录
    checkpoint_dir = Path('checkpoints/distilled')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 训练循环
    print(f"\n🚀 开始蒸馏训练 ({args.epochs} epochs)...")
    print("="*80)
    
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        # 如果启用渐进式蒸馏，更新参数
        if args.progressive:
            temperature, alpha, stage = config_progressive.get_params(epoch)
            
            # 重新创建训练器（更新参数）
            trainer.distillation_loss = DistillationLoss(temperature, alpha)
            
            print(f"\n📍 Epoch {epoch+1}/{args.epochs} - {stage}")
            print(f"   温度: {temperature:.1f}, 蒸馏权重: {alpha:.1f}")
        else:
            print(f"\n📍 Epoch {epoch+1}/{args.epochs}")
        
        # 训练阶段
        student_model.train()
        train_losses = []
        
        with tqdm(train_loader, desc="训练") as pbar:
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
                
                # 更新进度条
                pbar.set_postfix({
                    'loss': f"{loss_dict['total']:.4f}",
                    'kl': f"{loss_dict['kl_loss']:.4f}",
                    'ce': f"{loss_dict['ce_loss']:.4f}"
                })
        
        # 学习率调整
        scheduler.step()
        
        # 验证阶段
        if (epoch + 1) % args.val_interval == 0:
            print("\n🔍 验证中...")
            student_model.eval()
            val_losses = []
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    
                    # 标准前向传播（不使用蒸馏）
                    outputs = student_model(input_ids, return_dict=True)
                    loss = nn.functional.cross_entropy(
                        outputs['plan_logits'].reshape(-1, outputs['plan_logits'].shape[-1]),
                        batch['action_labels'].reshape(-1),
                        ignore_index=-100
                    )
                    val_losses.append(loss.item())
            
            avg_val_loss = np.mean(val_losses)
            avg_train_loss = np.mean(train_losses)
            
            print(f"   训练损失: {avg_train_loss:.4f}")
            print(f"   验证损失: {avg_val_loss:.4f}")
            
            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_checkpoint = checkpoint_dir / 'best.pt'
                torch.save(student_model.state_dict(), best_checkpoint)
                print(f"   ✅ 保存最佳模型: {best_checkpoint}")
        
        # 定期保存检查点
        if (epoch + 1) % args.checkpoint_interval == 0:
            checkpoint_path = checkpoint_dir / f'epoch_{epoch+1:03d}.pt'
            torch.save(student_model.state_dict(), checkpoint_path)
            print(f"✅ 保存检查点: {checkpoint_path}")
        
        # 打印阶段摘要
        summary = metrics.get_summary()
        print(f"\n📊 阶段摘要 (最近100个batch平均):")
        print(f"   KL损失: {summary['kl_loss_avg']:.4f}")
        print(f"   CE损失: {summary['ce_loss_avg']:.4f}")
        print(f"   总损失: {summary['total_loss_avg']:.4f}")
    
    # 训练完成
    print("\n" + "="*80)
    print("✅ 蒸馏训练完成!")
    print("="*80)
    
    # 保存最终模型
    final_path = checkpoint_dir / 'final.pt'
    torch.save(student_model.state_dict(), final_path)
    print(f"\n✅ 保存最终模型: {final_path}")
    
    print(f"\n📁 所有检查点已保存到: {checkpoint_dir}")
    print(f"   最佳模型: {checkpoint_dir / 'best.pt'}")
    print(f"   最终模型: {final_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='使用ONNX模型进行知识蒸馏的训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例使用:

# 基础蒸馏训练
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
    --batch-size 4
        """
    )
    
    # 数据和模型
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='训练数据目录')
    parser.add_argument('--teacher-onnx-path', type=str,
                        default='models/gpt2.onnx',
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
                        help='批大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='初始学习率')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='数据加载线程数')
    
    # 检查点
    parser.add_argument('--checkpoint-interval', type=int, default=10,
                        help='检查点保存间隔 (epochs)')
    parser.add_argument('--val-interval', type=int, default=5,
                        help='验证间隔 (epochs)')
    
    args = parser.parse_args()
    
    # 启动训练
    train_with_distillation(args)


if __name__ == '__main__':
    main()

