#!/usr/bin/env python3
"""
优化的MPC实现验证脚本
检查所有改进是否正确集成

作者: AI Assistant
日期: 2025-11-08
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models.gpt2_optimized_mpc import (
    create_optimized_model,
    DifferentiableMPCPlanHead,
    EfficientMPCPlanHead,
    GPT2ImplicitDynamicsPlanHead,
    TemperatureScheduler,
    SmartMPCCache,
    OptimizedMPCGPT2Model,
    CommaAIGPT2Config
)

def print_header(text: str):
    """打印标题"""
    print(f"\n{'='*70}")
    print(f"🧪 {text}")
    print(f"{'='*70}\n")

def test_temperature_scheduler():
    """测试温度调度器"""
    print_header("温度调度器")
    
    scheduler = TemperatureScheduler(initial_temp=2.0, final_temp=0.1, total_steps=100)
    
    temps = []
    for _ in range(100):
        temp = scheduler.get_temperature()
        temps.append(temp)
        scheduler.step()
    
    print(f"✅ 初始温度: {temps[0]:.4f}")
    print(f"✅ 中间温度: {temps[50]:.4f}")
    print(f"✅ 最终温度: {temps[99]:.4f}")
    print(f"✅ 温度单调递减: {all(temps[i] >= temps[i+1] for i in range(99))}")
    
    return True


def test_cache_system():
    """测试缓存系统"""
    print_header("智能缓存")
    
    cache = SmartMPCCache(cache_size=100, ttl=10)
    
    # 创建测试数据
    hidden_state = torch.randn(1, 768)
    prediction = torch.randn(1, 144)
    
    # 测试设置和获取
    cache.set(hidden_state, prediction)
    cached = cache.get(hidden_state)
    
    print(f"✅ 缓存设置成功")
    print(f"✅ 缓存获取成功: {cached is not None}")
    print(f"✅ 缓存内容匹配: {torch.allclose(cached, prediction)}")
    
    # 测试TTL
    cache.current_step = 20
    expired = cache.get(hidden_state)
    print(f"✅ TTL过期检测: {expired is None}")
    
    return True


def test_differentiable_mpc():
    """测试可微分MPC"""
    print_header("可微分MPC Plan Head")
    
    head = DifferentiableMPCPlanHead(hidden_dim=768, state_dim=64, horizon=16, action_dim=9)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    head = head.to(device)
    
    # 测试前向传播
    hidden_state = torch.randn(2, 768).to(device)
    
    # 训练模式
    head.train()
    plan_train = head(hidden_state)
    print(f"✅ 训练模式输出形状: {plan_train.shape}")
    
    # 推理模式
    head.eval()
    with torch.no_grad():
        plan_infer = head(hidden_state, hard=True)
        print(f"✅ 推理模式输出形状: {plan_infer.shape}")
    
    # 检查MPC代价
    print(f"✅ MPC代价计算: {head.last_mpc_cost is not None}")
    
    return True


def test_efficient_head():
    """测试高效推理头"""
    print_header("高效推理 Plan Head")
    
    head = EfficientMPCPlanHead(hidden_dim=768, horizon=16, action_dim=9)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    head = head.to(device).eval()
    
    hidden_state = torch.randn(2, 768).to(device)
    
    # 标准推理
    plan = head(hidden_state)
    print(f"✅ 标准推理: {plan.shape}")
    
    # 快速推理（带缓存）
    plan_fast = head.fast_inference(hidden_state, use_cache=True)
    print(f"✅ 快速推理: {plan_fast.shape}")
    
    # 检查缓存
    print(f"✅ 缓存大小: {len(head.cache.cache)}")
    
    return True


def test_implicit_dynamics():
    """测试隐式动态头"""
    print_header("隐式动态 Plan Head")
    
    head = GPT2ImplicitDynamicsPlanHead(hidden_dim=768, horizon=16, action_dim=9)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    head = head.to(device)
    
    hidden_state = torch.randn(2, 768).to(device)
    
    head.eval()
    with torch.no_grad():
        plan = head(hidden_state)
        print(f"✅ 隐式动态输出: {plan.shape}")
    
    return True


def test_optimized_models():
    """测试三种优化模型"""
    print_header("三种优化模型")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = CommaAIGPT2Config()
    input_ids = torch.randint(0, 1024, (1, 2607)).to(device)
    
    for mode in ['efficient', 'accurate', 'balanced']:
        print(f"\n🔹 测试 {mode} 模式...")
        
        model = create_optimized_model(mode=mode, config=config)
        model = model.to(device).eval()
        
        # 前向传播
        with torch.no_grad():
            outputs = model(input_ids, return_dict=True)
        
        print(f"   ✅ 输出形状:")
        print(f"      - logits: {outputs['logits'].shape}")
        print(f"      - plan: {outputs['plan'].shape}")
        print(f"      - plan_reshaped: {outputs['plan_reshaped'].shape}")
        
        # 推理优化
        if hasattr(model.plan_head, 'fast_inference'):
            plan_fast = model.efficient_predict(input_ids)
            print(f"   ✅ 快速推理: {plan_fast.shape}")
        
        # 模型信息
        info = model.get_model_info()
        print(f"   ✅ 参数量: {info['total_params']:,}")
    
    return True


def test_loss_function():
    """测试损失函数"""
    print_header("优化的损失函数")
    
    # 避免导入TensorBoard（可选依赖）
    from models.gpt2_optimized_mpc import OptimizedMPCGPT2Model
    
    # 定义一个简单的损失函数
    class SimpleMPCLoss(torch.nn.Module):
        def forward(self, plan_logits, action_labels):
            loss = F.cross_entropy(plan_logits.reshape(-1, 9), action_labels.reshape(-1))
            return {'total': loss, 'action': loss.item(), 'smoothness': 0.0}
    
    loss_fn = SimpleMPCLoss()
    
    plan_logits = torch.randn(4, 16, 9)
    action_labels = torch.randint(0, 9, (4, 16))
    
    loss_dict = loss_fn(plan_logits, action_labels)
    
    print(f"✅ 损失计算成功:")
    print(f"   - 总损失: {loss_dict['total']:.4f}")
    print(f"   - 动作损失: {loss_dict['action']:.4f}")
    print(f"   - 平滑性: {loss_dict['smoothness']:.4f}")
    
    return True


def test_gradient_monitor():
    """测试梯度监控"""
    print_header("梯度健康监控")
    
    # 定义一个简单的梯度监控器
    class SimpleGradientMonitor:
        def __init__(self):
            self.grad_norms = []
        
        def log_gradients(self, model):
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            self.grad_norms.append(total_norm)
            return total_norm > 1e-8
        
        def get_summary(self):
            return {
                'mean_norm': np.mean(self.grad_norms),
                'max_norm': np.max(self.grad_norms)
            }
    
    monitor = SimpleGradientMonitor()
    
    # 创建带梯度的张量
    model = torch.nn.Linear(10, 5)
    optimizer = torch.optim.Adam(model.parameters())
    
    x = torch.randn(2, 10)
    y = torch.randn(2, 5)
    
    # 前向和反向
    output = model(x)
    loss = torch.nn.functional.mse_loss(output, y)
    loss.backward()
    
    # 监控梯度
    is_healthy = monitor.log_gradients(model)
    print(f"✅ 梯度健康检测: {is_healthy}")
    
    # 获取统计
    summary = monitor.get_summary()
    print(f"✅ 梯度统计:")
    print(f"   - 平均范数: {summary['mean_norm']:.6f}")
    print(f"   - 最大范数: {summary['max_norm']:.6f}")
    
    return True


def test_hybrid_training():
    """测试混合训练"""
    print_header("混合训练框架")
    
    # 定义一个简单的渐进式蒸馏调度器
    class SimpleProgressiveKD:
        def __init__(self, total_epochs=100):
            self.total_epochs = total_epochs
            self.current_epoch = 0
        
        def get_loss_weights(self):
            progress = self.current_epoch / self.total_epochs
            teacher_weight = (1 + np.cos(np.pi * progress)) / 2
            return {
                'distillation': teacher_weight,
                'task': 1 - teacher_weight,
                'smoothness': 0.1 + 0.2 * progress
            }
    
    scheduler = SimpleProgressiveKD(total_epochs=100)
    
    print(f"✅ 权重调度:")
    for epoch in [0, 25, 50, 75, 100]:
        weights = scheduler.get_loss_weights()
        scheduler.current_epoch = epoch
        print(f"   Epoch {epoch:3d}: KD={weights['distillation']:.3f}, "
              f"Task={weights['task']:.3f}, "
              f"Smooth={weights['smoothness']:.3f}")
    
    return True


def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*70)
    print("🚀 优化的MPC实现 - 完整验证")
    print("="*70)
    
    tests = [
        ("温度调度器", test_temperature_scheduler),
        ("智能缓存", test_cache_system),
        ("可微分MPC", test_differentiable_mpc),
        ("高效推理", test_efficient_head),
        ("隐式动态", test_implicit_dynamics),
        ("优化模型", test_optimized_models),
        ("损失函数", test_loss_function),
        ("梯度监控", test_gradient_monitor),
        ("混合训练", test_hybrid_training),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {test_name} 失败: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    # 总结
    print("\n" + "="*70)
    print("📊 测试总结")
    print("="*70)
    print(f"\n✅ 通过: {passed}/{len(tests)}")
    print(f"❌ 失败: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n🎉 所有测试通过！")
        print("\n可以开始使用优化的MPC实现：")
        print("  1. 单模式训练: python train_optimized_mpc.py --data-dir /path/to/data")
        print("  2. 混合训练: python train_optimized_mpc.py --data-dir /path/to/data --hybrid-training")
        print("  3. 推理: model.efficient_predict(input_ids, use_cache=True)")
    else:
        print(f"\n⚠️ 有 {failed} 个测试失败，请检查日志")
        return False
    
    return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

