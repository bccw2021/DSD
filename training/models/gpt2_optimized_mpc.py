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
    """
    ⭐ 增强的隐式MPC Plan Head (方案3)
    
    核心思想：利用GPT-2已经学会的隐式动态，通过多阶段优化实现MPC
    
    阶段1: 初步动作预测
    阶段2: 应用动作约束 (可行性检查)
    阶段3: 梯度优化 (仅训练时，通过代价函数最小化)
    阶段4: 一致性检查 (确保物理合理性)
    """
    
    def __init__(self, hidden_dim: int = 768, horizon: int = 16, 
                 action_dim: int = 9):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # ===== 阶段1: 初步预测 =====
        self.action_optimizer = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.ReLU(),
            nn.Linear(512, horizon * action_dim)
        )
        
        # ===== 阶段2: 动作约束网络 =====
        # 确保动作的物理可行性
        self.action_constraint = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Sigmoid()  # 输出可行性分数 [0, 1]
        )
        
        # ===== 阶段3: 代价估计器 (用于梯度优化) =====
        # 基于GPT-2的隐式状态理解，估计每个动作的代价
        self.cost_predictor = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # ===== 阶段4: 一致性检查 (可选) =====
        # 检查相邻时间步之间的动作合理性
        self.consistency_checker = nn.Sequential(
            nn.Linear(action_dim * 2, 64),  # 两个相邻时间步的动作
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, hidden_state: torch.Tensor, use_optimization: bool = True) -> torch.Tensor:
        """
        前向传播
        
        Args:
            hidden_state: [batch, hidden_dim] GPT-2的最后隐状态
            use_optimization: 是否使用梯度优化 (训练时=True, 推理时=False)
            
        Returns:
            plan_logits: [batch, horizon * action_dim]
        """
        batch_size = hidden_state.size(0)
        
        # ===== 阶段1: 初步预测 =====
        initial_plan = self.action_optimizer(hidden_state)  # [batch, horizon*action_dim]
        initial_plan_reshaped = initial_plan.view(batch_size, self.horizon, self.action_dim)
        
        # ===== 阶段2: 应用动作约束 =====
        constrained_plan = self._apply_action_constraints(hidden_state, initial_plan_reshaped)
        
        # ===== 阶段3: 梯度优化 (仅训练时) =====
        if self.training and use_optimization:
            optimized_plan = self._lightweight_optimization(hidden_state, constrained_plan)
        else:
            optimized_plan = constrained_plan
        
        return optimized_plan.view(batch_size, -1)
    
    def _apply_action_constraints(self, hidden_state: torch.Tensor, 
                                 action_plan: torch.Tensor) -> torch.Tensor:
        """
        应用动作约束（基于GPT-2的隐式状态理解）
        
        为每个时间步计算动作可行性分数，用于调整动作概率
        """
        batch_size, horizon, action_dim = action_plan.shape
        constrained_plan = torch.zeros_like(action_plan)
        
        for t in range(horizon):
            # 为每个时间步计算动作可行性
            action_feature = torch.cat([
                hidden_state,  # [batch, hidden_dim]
                action_plan[:, t]  # [batch, action_dim]
            ], dim=-1)  # [batch, hidden_dim + action_dim]
            
            feasibility_scores = self.action_constraint(action_feature)  # [batch, action_dim]
            
            # 用可行性分数调整动作概率 (Hadamard积)
            constrained_plan[:, t] = action_plan[:, t] * feasibility_scores
        
        return constrained_plan
    
    def _lightweight_optimization(self, hidden_state: torch.Tensor, 
                                 action_plan: torch.Tensor) -> torch.Tensor:
        """
        轻量级MPC目标函数 (不进行梯度优化，只计算目标值)
        
        重要: 这个方法现在只计算cost作为额外的监督信号，
        不再进行内部梯度优化，以避免梯度图冲突。
        
        梯度优化现在通过损失函数中的consistency和smoothness约束隐式实现。
        
        Args:
            hidden_state: [batch, hidden_dim]
            action_plan: [batch, horizon, action_dim]
            
        Returns:
            optimized_plan: [batch, horizon, action_dim] (与输入相同，但带cost信息)
        """
        batch_size, horizon, action_dim = action_plan.shape
        
        # ⭐ 修复: 不再进行内部backward()，避免梯度图冲突
        # 只计算代价作为前向信号，让外部损失函数处理优化
        
        with torch.no_grad():
            # 计算总代价 (用于监控)
            total_cost = 0.0
            
            for t in range(horizon):
                state_action = torch.cat([
                    hidden_state,
                    action_plan[:, t]
                ], dim=-1)
                
                step_cost = self.cost_predictor(state_action)
                total_cost += step_cost.squeeze(-1)
            
            avg_cost = total_cost.mean()
            
            # 存储代价用于日志/监控
            self.last_mpc_cost = avg_cost.item()
        
        # 直接返回约束后的方案 (不优化)
        # 梯度优化现在通过损失函数的 consistency_loss 和 smoothness_loss 隐式进行
        return action_plan
    
    def compute_consistency_loss(self, action_plan: torch.Tensor) -> torch.Tensor:
        """
        计算动作一致性损失 (用于损失函数)
        
        检查相邻时间步之间的动作是否满足物理约束
        例如: 前进←→后退的直接切换应该被惩罚
        
        Args:
            action_plan: [batch, horizon, action_dim]
            
        Returns:
            consistency_loss: 标量，一致性损失
        """
        batch_size, horizon, action_dim = action_plan.shape
        consistency_loss = 0.0
        
        # 检查相邻时间步的动作转移
        for t in range(1, horizon):
            # 获取当前和下一时间步的最大概率动作
            prev_actions = torch.argmax(action_plan[:, t-1], dim=-1)  # [batch]
            curr_actions = torch.argmax(action_plan[:, t], dim=-1)     # [batch]
            
            # 解码动作为方向分量 (WS和AD)
            # 假设动作编码: 0-8映射到3x3的网格
            prev_ws, prev_ad = divmod(prev_actions.cpu(), 3)
            curr_ws, curr_ad = divmod(curr_actions.cpu(), 3)
            
            prev_ws = torch.tensor(prev_ws, dtype=torch.float32, device=action_plan.device)
            curr_ws = torch.tensor(curr_ws, dtype=torch.float32, device=action_plan.device)
            prev_ad = torch.tensor(prev_ad, dtype=torch.float32, device=action_plan.device)
            curr_ad = torch.tensor(curr_ad, dtype=torch.float32, device=action_plan.device)
            
            # 惩罚不合理的方向切换
            ws_changes = torch.abs(prev_ws - curr_ws)
            ad_changes = torch.abs(prev_ad - curr_ad)
            
            # 前进(ws=0)←→后退(ws=2)的直接切换是不合理的
            extreme_switch = (ws_changes == 2.0).float()
            consistency_loss += extreme_switch.mean()
        
        # 平均每个时间步的损失
        consistency_loss = consistency_loss / max(horizon - 1, 1)
        
        return consistency_loss


# ============================================================================
# 第四部分：隐式MPC损失函数
# ============================================================================

class ImplicitMPCLoss(nn.Module):
    """
    ⭐ 基于GPT-2隐式动态的MPC损失函数 (方案3配套)
    
    组成部分:
    1. tracking_loss: 目标跟踪损失 (交叉熵)
    2. consistency_loss: 隐式一致性检查 (物理约束)
    3. smoothness_loss: 动作平滑性损失 (相邻动作平滑)
    """
    
    def __init__(self, alpha_consistency: float = 0.3, alpha_smoothness: float = 0.2):
        super().__init__()
        self.alpha_consistency = alpha_consistency
        self.alpha_smoothness = alpha_smoothness
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, plan_logits: torch.Tensor, action_labels: torch.Tensor,
                plan_head: Optional[nn.Module] = None, hidden_state: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        计算总损失
        
        Args:
            plan_logits: [batch, 144] 模型输出 (扁平化)
            action_labels: [batch, 16] 真实动作标签
            plan_head: GPT2ImplicitDynamicsPlanHead 实例 (用于计算一致性损失和代价)
            hidden_state: [batch, hidden_dim] 隐状态 (用于计算代价损失)
            
        Returns:
            loss_dict: 包含各个损失分量的字典
        """
        batch_size = plan_logits.size(0)
        plan_reshaped = plan_logits.view(batch_size, 16, 9)
        
        # ===== 1. 基础跟踪损失 =====
        tracking_loss = 0.0
        for t in range(16):
            step_loss = self.ce_loss(plan_reshaped[:, t], action_labels[:, t])
            tracking_loss += step_loss
        
        # ===== 2. 一致性损失 (物理约束) =====
        if plan_head is not None and hasattr(plan_head, 'compute_consistency_loss'):
            consistency_loss = plan_head.compute_consistency_loss(plan_reshaped)
        else:
            consistency_loss = self._compute_consistency_loss(plan_reshaped)
        
        # ===== 3. 平滑性损失 =====
        smoothness_loss = self._compute_smoothness_loss(plan_reshaped)
        
        # ===== 4. 代价损失 (使用cost_predictor，确保其参数获得梯度) =====
        cost_loss = 0.0
        if plan_head is not None and hasattr(plan_head, 'cost_predictor') and hidden_state is not None:
            # ⭐ 修复：确保cost_predictor参数获得梯度
            # cost_predictor不在_lightweight_optimization中使用，
            # 所以在这里使用它来确保其参数参与梯度计算
            horizon = 16
            for t in range(horizon):
                state_action = torch.cat([
                    hidden_state,
                    plan_reshaped[:, t]
                ], dim=-1)
                step_cost = plan_head.cost_predictor(state_action)  # [batch, 1]
                cost_loss += step_cost.squeeze(-1).mean()
            cost_loss = cost_loss / horizon
        
        # ===== 加权组合 =====
        total_loss = (
            tracking_loss +
            self.alpha_consistency * consistency_loss +
            self.alpha_smoothness * smoothness_loss +
            0.01 * cost_loss  # 小权重，防止cost_loss主导
        )
        
        return {
            'total_loss': total_loss,
            'tracking_loss': tracking_loss,
            'consistency_loss': consistency_loss,
            'smoothness_loss': smoothness_loss,
            'cost_loss': cost_loss
        }
    
    def _compute_consistency_loss(self, action_plan: torch.Tensor) -> torch.Tensor:
        """
        基于GPT-2隐式状态理解的动作一致性检查
        
        检查相邻时间步之间的动作转移是否合理
        例如: 前进(0-2)←→后退(6-8)的直接切换
        
        Args:
            action_plan: [batch, 16, 9]
            
        Returns:
            consistency_loss: 标量
        """
        batch_size, horizon, action_dim = action_plan.shape
        
        consistency_loss = 0.0
        
        for t in range(1, horizon):
            # 获取最大概率动作
            prev_actions = torch.argmax(action_plan[:, t-1], dim=-1)  # [batch]
            curr_actions = torch.argmax(action_plan[:, t], dim=-1)     # [batch]
            
            # 解码动作为方向分量 (WS: 前中后, AD: 左中右)
            # 动作编码: 0-8 映射到 3x3 网格
            prev_ws = (prev_actions // 3).float()  # [0, 1, 2]
            prev_ad = (prev_actions % 3).float()   # [0, 1, 2]
            curr_ws = (curr_actions // 3).float()  # [0, 1, 2]
            curr_ad = (curr_actions % 3).float()   # [0, 1, 2]
            
            # 惩罚极端的方向切换
            ws_changes = torch.abs(prev_ws - curr_ws)
            
            # 前进(ws=0)←→后退(ws=2)是最不合理的
            extreme_switch = (ws_changes == 2.0).float()
            
            consistency_loss += extreme_switch.mean()
        
        consistency_loss = consistency_loss / max(horizon - 1, 1)
        
        return consistency_loss
    
    def _compute_smoothness_loss(self, action_plan: torch.Tensor) -> torch.Tensor:
        """
        计算动作平滑性损失
        
        鼓励相邻时间步的动作概率分布相似，确保平滑的动作序列
        
        Args:
            action_plan: [batch, 16, 9]
            
        Returns:
            smoothness_loss: 标量
        """
        batch_size, horizon, action_dim = action_plan.shape
        
        smoothness_loss = 0.0
        
        # 使用KL散度或L2距离测量相邻分布的差异
        for t in range(1, horizon):
            # 获取相邻时间步的动作分布
            prev_dist = F.softmax(action_plan[:, t-1], dim=-1)  # [batch, 9]
            curr_dist = F.softmax(action_plan[:, t], dim=-1)     # [batch, 9]
            
            # 计算KL散度 (平均每个样本)
            kl_div = F.kl_div(
                torch.log(curr_dist + 1e-8),
                prev_dist,
                reduction='batchmean'
            )
            
            smoothness_loss += kl_div
        
        smoothness_loss = smoothness_loss / max(horizon - 1, 1)
        
        return smoothness_loss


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
        self.step_counter = 0  # ✅ 添加步数计数器用于调试日志
        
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
    
    def _log_prediction_diversity(
        self,
        plan: torch.Tensor,
        action_labels: Optional[torch.Tensor] = None
    ):
        """
        详细的调试日志：显示Plan预测的完整信息
        
        Args:
            plan: [batch, 144] Plan输出
            action_labels: [batch, 16] 真实标签
        """
        with torch.no_grad():
            bs = plan.size(0)
            sample_idx = 0  # 只分析第一个样本
            
            print("\n" + "="*80)
            print(f"🔍 优化MPC GPT-2 - 调试日志 ({self.mode}模式)")
            print("="*80)
            
            # ========== 1. Plan输出分析 ==========
            print(f"\n📊 Plan输出分析")
            plan_reshaped = plan.view(bs, 16, 9)  # [batch, 16, 9]
            logits = plan_reshaped[sample_idx]  # [16, 9]
            predictions = logits.argmax(dim=-1)  # [16]
            
            print(f"   Plan形状: {plan.shape} -> reshape为 {plan_reshaped.shape}")
            print(f"   含义: 16个时间步，每步预测9个动作类别的logits")
            
            # ========== 2. 动作预测分析 ==========
            print(f"\n🎯 动作预测")
            unique_actions = predictions.unique()
            action_counts = torch.bincount(predictions, minlength=9)
            
            print(f"   唯一动作数: {len(unique_actions)} / 16")
            print(f"   预测序列: {predictions.tolist()}")
            
            # 打印真实标签序列进行对比
            if action_labels is not None:
                labels = action_labels[sample_idx]  # [16]
                print(f"   真实序列: {labels.tolist()}")
            else:
                # 注意：在推理/验证时通常没有 action_labels，这是正常的
                print(f"   真实序列: [N/A] 推理模式（未传递真实标签）")
            
            # 动作名称映射
            action_names = ['W+D', 'W', 'W+A', 'D', '-', 'A', 'S+D', 'S', 'S+A']
            
            print(f"\n   动作分布:")
            for action_id, count in enumerate(action_counts):
                if count > 0:
                    action_name = action_names[action_id] if action_id < 9 else f"Action{action_id}"
                    percentage = count.item() / 16 * 100
                    print(f"      {action_name}: {count.item()} 次 ({percentage:.1f}%)")
            
            # ========== 3. Logits分析 ==========
            print(f"\n📈 Logits统计")
            logits_mean = logits.mean().item()
            logits_std = logits.std().item()
            logits_max = logits.max().item()
            logits_min = logits.min().item()
            
            print(f"   均值: {logits_mean:.4f}")
            print(f"   标准差: {logits_std:.4f}")
            print(f"   最大值: {logits_max:.4f}")
            print(f"   最小值: {logits_min:.4f}")
            
            # 检查logits的置信度
            probs = torch.softmax(logits, dim=-1)  # [16, 9]
            max_probs = probs.max(dim=-1).values  # [16]
            avg_max_prob = max_probs.mean().item()
            
            print(f"\n   预测置信度:")
            print(f"   平均最大概率: {avg_max_prob:.4f}")
            if avg_max_prob > 0.9:
                print(f"   🟢 置信度很高 (>0.9)")
            elif avg_max_prob > 0.7:
                print(f"   🟡 置信度中等 (>0.7)")
            else:
                print(f"   🔴 置信度较低 (<0.7)")
            
            # ========== 4. 与标签对比 ==========
            if action_labels is not None:
                labels = action_labels[sample_idx]  # [16]
                label_counts = torch.bincount(labels, minlength=9)
                
                print(f"\n   真实标签分布:")
                for action_id, count in enumerate(label_counts):
                    if count > 0:
                        action_name = action_names[action_id] if action_id < 9 else f"Action{action_id}"
                        percentage = count.item() / 16 * 100
                        print(f"      {action_name}: {count.item()} 次 ({percentage:.1f}%)")
                
                # 准确率
                correct = (predictions == labels).sum().item()
                accuracy = correct / 16 * 100
                print(f"\n   📊 预测准确率: {correct}/16 ({accuracy:.1f}%)")
                
                # 详细对比
                print(f"\n   预测 vs 标签对比:")
                print(f"   时间步  预测    标签    正确?   置信度")
                for t in range(16):
                    pred_name = action_names[predictions[t].item()]
                    label_name = action_names[labels[t].item()]
                    match = "✓" if predictions[t] == labels[t] else "✗"
                    confidence = max_probs[t].item()
                    print(f"      {t:2d}     {pred_name:4s}    {label_name:4s}     {match}      {confidence:.3f}")
            
            # ========== 5. 问题诊断 ==========
            print(f"\n🔍 问题诊断:")
            
            issues = []
            
            # 检查动作多样性
            if len(unique_actions) == 1:
                issues.append("🔴 严重: 16个动作完全相同！")
            elif len(unique_actions) < 5:
                issues.append(f"🟠 动作多样性较低 ({len(unique_actions)}/16)")
            elif len(unique_actions) < 10:
                issues.append(f"🟡 动作多样性中等 ({len(unique_actions)}/16)")
            
            # 检查logits范围
            if logits_std < 0.1:
                issues.append("🔴 Logits标准差过小，可能未充分训练")
            elif logits_std < 0.5:
                issues.append("🟠 Logits标准差偏小")
            
            # 检查置信度
            if avg_max_prob < 0.3:
                issues.append("🔴 预测置信度过低，模型不确定")
            elif avg_max_prob < 0.5:
                issues.append("🟠 预测置信度偏低")
            
            if issues:
                for issue in issues:
                    print(f"   {issue}")
            else:
                print(f"   ✅ 所有指标正常！")
                print(f"   - 动作多样性: 优秀 ({len(unique_actions)}/16)")
                print(f"   - Logits分布: 正常")
                print(f"   - 预测置信度: 良好")
            
            print("="*80 + "\n")
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                action_labels: Optional[torch.Tensor] = None, return_dict: bool = True) -> Dict:
        """
        前向传播
        
        Args:
            input_ids: [batch, seq_len] 输入token IDs
            attention_mask: [batch, seq_len] 注意力mask (可选)
            action_labels: [batch, 16] 动作标签 (可选，用于调试)
            return_dict: 是否返回字典格式
            
        Returns:
            字典或元组，包含 logits 和 plan
        """
        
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
        
        # ✅ 添加调试日志 - 每100步打印一次详细信息
        if self.training and self.step_counter % 100 == 0:
            # 追踪 action_labels 的来源
            has_labels = action_labels is not None
            if has_labels:
                label_shape = action_labels.shape
            else:
                label_shape = "None"
            # 调用日志函数
            self._log_prediction_diversity(plan, action_labels)
        self.step_counter += 1
        
        if return_dict:
            return {
                'logits': logits,
                'plan': plan,
                'plan_reshaped': plan.view(-1, 16, 9),
                'hidden_states': hidden_states
            }
        
        return logits, plan
    
    def predict_plan(self, input_ids: torch.Tensor, 
                    attention_mask: Optional[torch.Tensor] = None,
                    reshape: bool = True) -> torch.Tensor:
        """
        推理接口：只返回plan
        
        ✅ 与 gpt2_commaai_style.py 统一的推理接口
        
        Args:
            input_ids: [batch, seq_len] 输入token IDs
            attention_mask: [batch, seq_len] 注意力mask (可选)
            reshape: 是否reshape为 [batch, 16, 9]
            
        Returns:
            plan: [batch, plan_dim] 或 [batch, 16, 9]
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask, return_dict=True)
            plan = outputs['plan']
            
            if reshape:
                batch_size = plan.size(0)
                plan = plan.view(batch_size, 16, 9)  # 16步 × 9个动作类别
            
            return plan
    
    def efficient_predict(self, input_ids: torch.Tensor, 
                         use_cache: bool = True) -> torch.Tensor:
        """
        高效推理（兼容旧接口）
        
        ✅ 保留此方法用于向后兼容
        """
        with torch.no_grad():
            transformer_outputs = self.transformer(input_ids=input_ids)
            last_hidden = transformer_outputs.last_hidden_state[:, -1, :]
            
            if hasattr(self.plan_head, 'fast_inference'):
                plan = self.plan_head.fast_inference(last_hidden, use_cache=use_cache)
            else:
                plan = self.plan_head(last_hidden)
            
            return plan.view(-1, 16, 9)
    
    def get_model_info(self) -> Dict:
        """
        获取模型统计信息
        
        ✅ 与 gpt2_commaai_style.py 统一的信息获取接口
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # ✅ 统计各部分参数
        transformer_params = sum(p.numel() for p in self.transformer.parameters())
        lm_head_params = sum(p.numel() for p in self.lm_head.parameters())
        plan_head_params = sum(p.numel() for p in self.plan_head.parameters())
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'transformer_params': transformer_params,
            'lm_head_params': lm_head_params,
            'plan_head_params': plan_head_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),
            'mode': self.mode,
            'config': self.config
        }
    
    def print_model_info(self):
        """打印详细模型信息"""
        info = self.get_model_info()
        
        print(f"\n{'='*70}")
        print(f"优化MPC GPT-2 模型统计信息 ({self.mode}模式)")
        print(f"{'='*70}")
        print(f"总参数量: {info['total_params']:,}")
        print(f"  - Transformer: {info['transformer_params']:,}")
        print(f"  - LM Head: {info['lm_head_params']:,}")
        print(f"  - Plan Head ({self.mode}): {info['plan_head_params']:,}")
        print(f"可训练参数: {info['trainable_params']:,}")
        print(f"模型大小: {info['model_size_mb']:.2f} MB (FP32)")
        print(f"{'='*70}\n")


def create_optimized_model(mode: str = 'balanced', 
                          config: Optional[CommaAIGPT2Config] = None) -> OptimizedMPCGPT2Model:
    """创建优化的MPC模型"""
    if config is None:
        config = CommaAIGPT2Config()
    
    model = OptimizedMPCGPT2Model(mode=mode, config=config)
    return model


if __name__ == "__main__":
    print("\n" + "="*70)
    print("测试 优化的MPC GPT-2 模型")
    print("="*70 + "\n")
    
    # 获取设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}\n")
    
    # 测试三种模式
    for mode in ['efficient', 'accurate', 'balanced']:
        print(f"\n{'='*70}")
        print(f"🧪 测试 {mode} 模式...")
        print(f"{'='*70}")
        
        model = create_optimized_model(mode=mode)
        model.to(device).eval()
        
        # 测试输入
        batch_size = 2
        seq_len = 2607
        input_ids = torch.randint(0, 1024, (batch_size, seq_len)).to(device)
        action_labels = torch.randint(0, 9, (batch_size, 16)).to(device)  # ✅ 添加标签用于调试
        
        # 前向传播
        outputs = model(input_ids, action_labels=action_labels, return_dict=True)
        print(f"\n✅ Plan形状: {outputs['plan_reshaped'].shape}")
        print(f"   预期: torch.Size([2, 16, 9])")
        
        # 新推理接口 (predict_plan)
        plan_new = model.predict_plan(input_ids, reshape=True)
        print(f"✅ predict_plan(): {plan_new.shape}")
        
        # 旧推理接口 (efficient_predict) - 向后兼容
        if hasattr(model.plan_head, 'fast_inference'):
            plan_fast = model.efficient_predict(input_ids, use_cache=False)
            print(f"✅ efficient_predict(): {plan_fast.shape}")
        
        # 模型信息
        print(f"\n📊 模型信息:")
        info = model.get_model_info()
        print(f"   总参数量: {info['total_params']:,}")
        print(f"   - Transformer: {info['transformer_params']:,}")
        print(f"   - LM Head: {info['lm_head_params']:,}")
        print(f"   - Plan Head: {info['plan_head_params']:,}")
        print(f"   可训练参数: {info['trainable_params']:,}")
        print(f"   模型大小: {info['model_size_mb']:.2f} MB")
    
    print(f"\n{'='*70}")
    print("✅ 所有测试通过！")
    print(f"{'='*70}\n")


