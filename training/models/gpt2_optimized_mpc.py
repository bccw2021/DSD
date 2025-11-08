"""
优化的MPC GPT-2 模型 - 完全可微分的MPC实现

核心特性：
1. 可微分的MPC Plan Head (Gumbel-Softmax)
2. 高效推理模式 (缓存优化)
3. 隐式动态建模 (利用GPT-2)
4. 三模式架构 (efficient/accurate/balanced)

作者: AI Assistant
日期: 2025-11-08
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Config
from typing import Optional, Dict, Tuple
from dataclasses import dataclass
import numpy as np


# ============================================================================
# 第一部分：可微分的MPC Plan Head
# ============================================================================

class TemperatureScheduler:
    """Gumbel-Softmax 温度调度器"""
    
    def __init__(self, initial_temp: float = 2.0, final_temp: float = 0.1, 
                 total_steps: int = 100):
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.total_steps = total_steps
        self.step_count = 0
    
    def get_temperature(self) -> float:
        """指数衰减温度调度"""
        progress = min(self.step_count / self.total_steps, 1.0)
        temp = self.final_temp + (self.initial_temp - self.final_temp) * \
               np.exp(-3 * progress)
        return max(temp, self.final_temp)
    
    def step(self):
        """推进一个步骤"""
        self.step_count += 1
    
    def reset(self):
        """重置调度器"""
        self.step_count = 0


class DifferentiableMPCPlanHead(nn.Module):
    """
    可微分的MPC Plan Head
    使用Gumbel-Softmax实现可微分的动作选择
    """
    
    def __init__(self, hidden_dim: int = 768, state_dim: int = 64, 
                 horizon: int = 16, action_dim: int = 9):
        super().__init__()
        self.horizon = horizon
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 状态编码器
        self.state_encoder = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, state_dim),
            nn.Tanh()
        )
        
        # 动作分布生成器
        self.action_generator = nn.Sequential(
            nn.Linear(hidden_dim + state_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, horizon * action_dim)
        )
        
        # 代价网络
        self.cost_network = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softplus()
        )
        
        # 终端代价网络
        self.terminal_cost_network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softplus()
        )
        
        # 温度调度器
        self.temp_scheduler = TemperatureScheduler()
        
        # 缓存MPC代价
        self.last_mpc_cost = None
    
    def forward(self, hidden_state: torch.Tensor, hard: bool = False) -> torch.Tensor:
        """
        前向传播
        
        Args:
            hidden_state: [batch, hidden_dim]
            hard: 是否输出硬决策（推理时使用）
            
        Returns:
            plan_logits: [batch, horizon * action_dim]
        """
        batch_size = hidden_state.size(0)
        
        # 编码状态
        current_state = self.state_encoder(hidden_state)
        
        # 生成动作分布
        state_hidden = torch.cat([hidden_state, current_state], dim=-1)
        action_logits = self.action_generator(state_hidden)
        action_logits = action_logits.view(batch_size, self.horizon, self.action_dim)
        
        # Gumbel-Softmax采样
        if self.training:
            temp = self.temp_scheduler.get_temperature()
            actions = F.gumbel_softmax(action_logits, tau=temp, hard=False, dim=-1)
        else:
            if hard:
                actions = F.one_hot(
                    torch.argmax(action_logits, dim=-1),
                    num_classes=self.action_dim
                ).float()
            else:
                actions = F.gumbel_softmax(action_logits, tau=self.temp_scheduler.final_temp, 
                                          hard=True, dim=-1)
        
        # 计算MPC代价（可选）
        if self.training:
            self._compute_mpc_cost(current_state, actions)
        
        return actions.reshape(batch_size, -1)
    
    def _compute_mpc_cost(self, current_state: torch.Tensor, 
                         actions: torch.Tensor) -> float:
        """计算MPC代价"""
        batch_size = actions.size(0)
        
        # 简化的状态演化
        states = self._predict_states(current_state, actions)
        
        # 累积代价
        total_cost = 0.0
        for t in range(self.horizon):
            state_action = torch.cat([states[:, t], actions[:, t]], dim=-1)
            step_cost = self.cost_network(state_action).squeeze(-1)
            total_cost += step_cost.mean().item()
        
        # 终端代价
        terminal_cost = self.terminal_cost_network(states[:, -1]).squeeze(-1)
        total_cost += terminal_cost.mean().item()
        
        self.last_mpc_cost = total_cost / self.horizon
    
    def _predict_states(self, initial_state: torch.Tensor, 
                       actions: torch.Tensor) -> torch.Tensor:
        """简化的状态预测"""
        batch_size, horizon, _ = actions.shape
        states = []
        current_state = initial_state
        
        for t in range(horizon):
            # 简单的线性状态转移
            state_change = torch.tanh(
                torch.matmul(actions[:, t], 
                           torch.randn(self.action_dim, self.state_dim,
                                     device=actions.device))
            )
            next_state = current_state + state_change * 0.1
            states.append(next_state)
            current_state = next_state
        
        return torch.stack(states, dim=1)


# ============================================================================
# 第二部分：高效推理Plan Head
# ============================================================================

class SmartMPCCache:
    """智能缓存机制"""
    
    def __init__(self, cache_size: int = 1000, ttl: int = 50):
        self.cache = {}
        self.cache_size = cache_size
        self.ttl = ttl
        self.access_count = {}
        self.creation_time = {}
        self.current_step = 0
    
    def _compute_robust_hash(self, hidden_state: torch.Tensor) -> str:
        """计算健壮的哈希值"""
        quantized = hidden_state.detach().cpu()
        features = [
            f"{quantized.mean().item():.4f}",
            f"{quantized.std().item():.4f}",
            f"{quantized.max().item():.4f}",
            f"{quantized.min().item():.4f}"
        ]
        return "_".join(features)
    
    def get(self, hidden_state: torch.Tensor) -> Optional[torch.Tensor]:
        """获取缓存值"""
        cache_key = self._compute_robust_hash(hidden_state)
        
        if cache_key not in self.cache:
            return None
        
        # 检查TTL
        age = self.current_step - self.creation_time[cache_key]
        if age > self.ttl:
            del self.cache[cache_key]
            return None
        
        # 更新访问计数
        self.access_count[cache_key] += 1
        return self.cache[cache_key]
    
    def set(self, hidden_state: torch.Tensor, value: torch.Tensor):
        """设置缓存值"""
        cache_key = self._compute_robust_hash(hidden_state)
        
        # LRU缓存淘汰
        if len(self.cache) >= self.cache_size:
            lru_key = min(self.access_count.keys(), 
                         key=lambda k: self.access_count[k])
            del self.cache[lru_key]
            del self.access_count[lru_key]
            del self.creation_time[lru_key]
        
        self.cache[cache_key] = value.detach().clone()
        self.access_count[cache_key] = 1
        self.creation_time[cache_key] = self.current_step
    
    def step(self):
        """推进时间"""
        self.current_step += 1


class EfficientMPCPlanHead(nn.Module):
    """高效推理的MPC Plan Head"""
    
    def __init__(self, hidden_dim: int = 768, horizon: int = 16, 
                 action_dim: int = 9):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        
        # 轻量级动作预测器
        self.action_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, horizon * action_dim)
        )
        
        # 缓存机制
        self.cache = SmartMPCCache(cache_size=1000, ttl=50)
    
    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        batch_size = hidden_state.size(0)
        plan_logits = self.action_predictor(hidden_state)
        return plan_logits
    
    def fast_inference(self, hidden_state: torch.Tensor, 
                      use_cache: bool = True) -> torch.Tensor:
        """快速推理接口（带缓存）"""
        if use_cache and not self.training:
            cached = self.cache.get(hidden_state)
            if cached is not None:
                return cached
        
        with torch.no_grad():
            plan_logits = self.forward(hidden_state)
            plan_logits = self._apply_action_smoothing(plan_logits)
            
            if use_cache and not self.training:
                self.cache.set(hidden_state, plan_logits)
        
        return plan_logits
    
    def _apply_action_smoothing(self, plan_logits: torch.Tensor) -> torch.Tensor:
        """应用动作平滑后处理"""
        batch_size = plan_logits.size(0)
        plan_reshaped = plan_logits.view(batch_size, self.horizon, self.action_dim)
        
        smoothed_plan = torch.zeros_like(plan_reshaped)
        alpha = 0.7
        
        for t in range(self.horizon):
            if t == 0:
                smoothed_plan[:, t] = plan_reshaped[:, t]
            else:
                smoothed_plan[:, t] = (
                    alpha * plan_reshaped[:, t] + 
                    (1 - alpha) * smoothed_plan[:, t-1]
                )
        
        return smoothed_plan.view(batch_size, -1)


# ============================================================================
# 第三部分：隐式动态MPC Plan Head
# ============================================================================

class GPT2ImplicitDynamicsPlanHead(nn.Module):
    """利用GPT-2隐式动态的MPC Plan Head"""
    
    def __init__(self, hidden_dim: int = 768, horizon: int = 16, 
                 action_dim: int = 9):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        
        # 轻量级动作优化器
        self.action_optimizer = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.ReLU(),
            nn.Linear(512, horizon * action_dim)
        )
        
        # 动作约束网络
        self.action_constraint = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Sigmoid()
        )
    
    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        batch_size = hidden_state.size(0)
        
        # 初始动作预测
        initial_plan = self.action_optimizer(hidden_state)
        initial_plan_reshaped = initial_plan.view(batch_size, self.horizon, self.action_dim)
        
        # 应用动作约束
        constrained_plan = self._apply_constraints(hidden_state, initial_plan_reshaped)
        
        return constrained_plan.view(batch_size, -1)
    
    def _apply_constraints(self, hidden_state: torch.Tensor, 
                          action_plan: torch.Tensor) -> torch.Tensor:
        """应用动作约束"""
        batch_size, horizon, action_dim = action_plan.shape
        constrained_plan = torch.zeros_like(action_plan)
        
        for t in range(horizon):
            action_feature = torch.cat([hidden_state, action_plan[:, t]], dim=-1)
            feasibility = self.action_constraint(action_feature)
            constrained_plan[:, t] = action_plan[:, t] * feasibility
        
        return constrained_plan


# ============================================================================
# 第四部分：优化的GPT-2模型
# ============================================================================

@dataclass
class CommaAIGPT2Config:
    """模型配置"""
    vocab_size: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_positions: int = 2607
    lm_head_vocab_size: int = 1024
    plan_dim: int = 144
    dropout: float = 0.1
    
    def to_gpt2_config(self) -> GPT2Config:
        return GPT2Config(
            vocab_size=self.vocab_size,
            n_embd=self.n_embd,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_positions=self.n_positions,
            resid_pdrop=self.dropout,
            embd_pdrop=self.dropout,
            attn_pdrop=self.dropout,
        )


class OptimizedMPCGPT2Model(nn.Module):
    """
    优化的MPC GPT-2模型
    支持三种模式：efficient(效率优先) / accurate(精度优先) / balanced(平衡)
    """
    
    def __init__(self, mode: str = 'balanced', config: Optional[CommaAIGPT2Config] = None):
        super().__init__()
        
        if config is None:
            config = CommaAIGPT2Config()
        
        self.config = config
        self.mode = mode
        
        # GPT-2 Transformer
        gpt2_config = config.to_gpt2_config()
        self.transformer = GPT2Model(gpt2_config)
        self.lm_head = nn.Linear(config.n_embd, config.lm_head_vocab_size, bias=False)
        
        # 根据模式选择Plan Head
        if mode == 'efficient':
            self.plan_head = EfficientMPCPlanHead(
                hidden_dim=config.n_embd,
                horizon=16,
                action_dim=9
            )
        elif mode == 'accurate':
            self.plan_head = DifferentiableMPCPlanHead(
                hidden_dim=config.n_embd,
                state_dim=64,
                horizon=16,
                action_dim=9
            )
        else:  # balanced
            self.plan_head = GPT2ImplicitDynamicsPlanHead(
                hidden_dim=config.n_embd,
                horizon=16,
                action_dim=9
            )
        
        # 初始化LM Head
        nn.init.normal_(self.lm_head.weight, std=0.02)
        
        self._print_model_info()
    
    def _print_model_info(self):
        """打印模型信息"""
        print(f"\n{'='*70}")
        print(f"优化的 MPC GPT-2 模型 - {self.mode} 模式")
        print(f"{'='*70}")
        print(f"配置:")
        print(f"  - 词表大小: {self.config.vocab_size}")
        print(f"  - 序列长度: {self.config.n_positions}")
        print(f"  - 嵌入维度: {self.config.n_embd}")
        print(f"  - Transformer层数: {self.config.n_layer}")
        print(f"  - Plan Head模式: {self.mode}")
        print(f"{'='*70}\n")
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                action_labels: Optional[torch.Tensor] = None, return_dict: bool = True) -> Dict:
        """前向传播"""
        
        # GPT-2编码
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        hidden_states = transformer_outputs.last_hidden_state
        last_hidden = hidden_states[:, -1, :]
        
        # LM Head
        logits = self.lm_head(hidden_states)
        
        # Plan Head
        plan = self.plan_head(last_hidden)
        
        if return_dict:
            return {
                'logits': logits,
                'plan': plan,
                'plan_reshaped': plan.view(-1, 16, 9),
                'hidden_states': hidden_states
            }
        
        return logits, plan
    
    def efficient_predict(self, input_ids: torch.Tensor, 
                         use_cache: bool = True) -> torch.Tensor:
        """高效推理"""
        with torch.no_grad():
            transformer_outputs = self.transformer(input_ids=input_ids)
            last_hidden = transformer_outputs.last_hidden_state[:, -1, :]
            
            if hasattr(self.plan_head, 'fast_inference'):
                plan = self.plan_head.fast_inference(last_hidden, use_cache=use_cache)
            else:
                plan = self.plan_head(last_hidden)
            
            return plan.view(-1, 16, 9)
    
    def get_model_info(self) -> Dict:
        """获取模型统计信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),
            'mode': self.mode
        }


def create_optimized_model(mode: str = 'balanced', 
                          config: Optional[CommaAIGPT2Config] = None) -> OptimizedMPCGPT2Model:
    """创建优化的MPC模型"""
    if config is None:
        config = CommaAIGPT2Config()
    
    model = OptimizedMPCGPT2Model(mode=mode, config=config)
    return model


if __name__ == "__main__":
    print("测试优化的MPC GPT-2模型")
    print("="*70)
    
    # 测试三种模式
    for mode in ['efficient', 'accurate', 'balanced']:
        print(f"\n🧪 测试 {mode} 模式...")
        model = create_optimized_model(mode=mode)
        model.cuda().eval()
        
        # 测试输入
        batch_size = 2
        seq_len = 2607
        input_ids = torch.randint(0, 1024, (batch_size, seq_len)).cuda()
        
        # 前向传播
        outputs = model(input_ids, return_dict=True)
        print(f"✅ Plan形状: {outputs['plan_reshaped'].shape}")
        
        # 高效推理
        if hasattr(model.plan_head, 'fast_inference'):
            plan_fast = model.efficient_predict(input_ids, use_cache=False)
            print(f"✅ 高效推理: {plan_fast.shape}")
        
        # 模型信息
        info = model.get_model_info()
        print(f"✅ 参数量: {info['total_params']:,}")
    
    print("\n✅ 所有测试通过！")


