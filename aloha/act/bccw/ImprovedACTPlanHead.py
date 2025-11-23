"""
核心改进点:
1. 每个Query独立获取潜变量特征(模仿ALOHA的style token)
2. 使用位置编码显式区分不同时间步
3. 多尺度Memory提取(不只依赖最后token)
"""

import torch
import torch.nn as nn
import math

class ImprovedACTPlanHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 768,
        horizon: int = 16,
        action_dim: int = 9,
        latent_dim: int = 32,
        num_decoder_layers: int = 2,
        nhead: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        # ===== 改进1: 独立的Query生成器 =====
        # 不再使用单一的learnable embedding
        self.query_generator = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, horizon * hidden_dim)
        )
        
        # ===== 改进2: 显式时间位置编码 =====
        self.time_embed = nn.Parameter(
            self._get_sinusoidal_encoding(horizon, hidden_dim)
        )
        
        # ===== 改进3: 多尺度Memory池化 =====
        # 提取序列的全局、中期、近期特征
        self.memory_pools = nn.ModuleList([
            nn.AdaptiveAvgPool1d(1),      # 全局
            nn.AdaptiveAvgPool1d(32),     # 中期
            nn.AdaptiveAvgPool1d(128),    # 近期
        ])
        self.memory_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        # ===== 改进4: 潜变量编码器(从多尺度特征) =====
        self.latent_encoder = nn.Sequential(
            nn.Linear(hidden_dim + horizon * action_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, latent_dim * 2)
        )

        # ===== 解码器保持不变 =====
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.pad_head = nn.Linear(hidden_dim, 1)

    def _get_sinusoidal_encoding(self, length, dim):
        """生成Sin-Cos位置编码(Transformer标准做法)"""
        pe = torch.zeros(length, dim)
        position = torch.arange(0, length).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() * 
                             -(math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def _extract_multiscale_context(self, hidden_states):
        """提取多尺度上下文特征(替代单一最后token)"""
        # hidden_states: [B, L, D]
        B, L, D = hidden_states.shape
        
        pooled_features = []
        for pool in self.memory_pools:
            # 转置到 [B, D, L] 进行池化
            pooled = pool(hidden_states.transpose(1, 2))  # [B, D, pool_size]
            pooled = pooled.mean(dim=-1)  # [B, D]
            pooled_features.append(pooled)
        
        # 拼接并融合
        context = torch.cat(pooled_features, dim=-1)  # [B, 3*D]
        return self.memory_fusion(context)  # [B, D]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        action_targets=None,
        deterministic: bool = False
    ):
        B, L, D = hidden_states.shape
        device = hidden_states.device

        # ===== Step 1: 多尺度上下文提取 =====
        context = self._extract_multiscale_context(hidden_states)  # [B, D]

        # ===== Step 2: 潜变量编码 =====
        if action_targets is None:
            # 推理阶段:用零向量填充
            action_flat = torch.zeros(B, self.horizon * self.action_dim, device=device)
        else:
            # 训练阶段:展平真实动作
            safe_labels = torch.clamp(action_targets, min=0)
            action_onehot = torch.nn.functional.one_hot(
                safe_labels, num_classes=self.action_dim
            ).float()
            action_flat = action_onehot.reshape(B, -1)

        latent_input = torch.cat([context, action_flat], dim=-1)
        latent_stats = self.latent_encoder(latent_input)
        mu, logvar = torch.chunk(latent_stats, 2, dim=-1)

        # 重参数化
        if deterministic and action_targets is None:
            z = mu
        else:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std

        # ===== Step 3: 生成差异化的Query序列 =====
        query_features = self.query_generator(z)  # [B, H*D]
        queries = query_features.view(B, self.horizon, D)  # [B, H, D]
        
        # 添加位置编码(确保不同时间步有差异)
        queries = queries + self.time_embed.unsqueeze(0)  # 广播[1,H,D]

        # ===== Step 4: Transformer解码 =====
        memory_mask = (attention_mask == 0) if attention_mask is not None else None
        decoded = self.decoder(
            queries,
            hidden_states,  # 使用完整序列作为memory
            memory_key_padding_mask=memory_mask
        )

        # ===== Step 5: 输出 =====
        action_logits = self.action_head(decoded)
        pad_logits = self.pad_head(decoded).squeeze(-1)

        return {
            'plan': action_logits.reshape(B, -1),  # [B, H*A]
            'plan_actions': action_logits,         # [B, H, A]
            'pad_logits': pad_logits,
            'mu': mu,
            'logvar': logvar,
        }


# ===== 使用示例 =====
if __name__ == "__main__":
    model = ImprovedACTPlanHead(
        hidden_dim=768,
        horizon=16,
        action_dim=9,
        latent_dim=32
    )
    
    # 模拟输入
    B, L = 4, 2607
    hidden_states = torch.randn(B, L, 768)
    action_labels = torch.randint(0, 9, (B, 16))
    
    outputs = model(hidden_states, action_targets=action_labels)
    
    print("✅ 输出检查:")
    print(f"  动作预测: {outputs['plan_actions'].shape}")  # [4, 16, 9]
    print(f"  Padding预测: {outputs['pad_logits'].shape}")  # [4, 16]
    print(f"  潜变量mu: {outputs['mu'].shape}")  # [4, 32]
    
    # 验证Query多样性
    with torch.no_grad():
        # 重新生成queries以检查
        z_test = torch.randn(B, 32)
        query_features = model.query_generator(z_test)
        queries = query_features.view(B, model.horizon, 768)
        
        # 计算不同时间步query的相似度
        norm_q = torch.nn.functional.normalize(queries[0], dim=-1)
        sim_matrix = torch.matmul(norm_q, norm_q.T)
        
        # 非对角线平均相似度
        mask = ~torch.eye(16, dtype=torch.bool)
        offdiag_sim = sim_matrix[mask].mean().item()
        
        print(f"\n📊 Query多样性检查:")
        print(f"  非对角线相似度: {offdiag_sim:.4f}")
        print(f"  {'✅ 多样性良好' if offdiag_sim < 0.7 else '⚠️ 仍需改进'}")