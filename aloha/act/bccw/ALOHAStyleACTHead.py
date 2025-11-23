"""
ALOHA核心技巧: 在Decoder的每一层注入潜变量
通过 FiLM (Feature-wise Linear Modulation) 动态调整特征

数学原理:
  对于decoder第l层的hidden state h_l:
  h'_l = γ(z) ⊙ h_l + β(z)
  其中 γ, β 是从潜变量 z 学习的尺度和偏移参数
"""

import torch
import torch.nn as nn
from torch.nn import TransformerDecoder, TransformerDecoderLayer

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation层"""
    def __init__(self, latent_dim: int, feature_dim: int):
        super().__init__()
        self.gamma_proj = nn.Linear(latent_dim, feature_dim)
        self.beta_proj = nn.Linear(latent_dim, feature_dim)
        
    def forward(self, features: torch.Tensor, latent: torch.Tensor):
        """
        Args:
            features: [B, L, D] decoder hidden states
            latent: [B, latent_dim] 潜变量
        Returns:
            modulated: [B, L, D] 调制后的特征
        """
        gamma = self.gamma_proj(latent).unsqueeze(1)  # [B, 1, D]
        beta = self.beta_proj(latent).unsqueeze(1)    # [B, 1, D]
        
        # FiLM变换: γ * x + β
        return gamma * features + beta


class LatentConditionedDecoderLayer(nn.TransformerDecoderLayer):
    """带潜变量条件的Transformer Decoder层"""
    def __init__(self, d_model, nhead, latent_dim, **kwargs):
        super().__init__(d_model, nhead, **kwargs)
        self.latent_dim = latent_dim
        
        # 在self-attention和cross-attention后各添加FiLM
        self.film_self_attn = FiLMLayer(latent_dim, d_model)
        self.film_cross_attn = FiLMLayer(latent_dim, d_model)
        
    def forward(self, tgt, memory, latent, **kwargs):
        """
        Args:
            tgt: [B, H, D] query序列
            memory: [B, L, D] encoder输出
            latent: [B, latent_dim] 潜变量
        """
        # ===== Self-Attention + FiLM =====
        tgt2 = self.self_attn(tgt, tgt, tgt, **kwargs)[0]
        tgt2 = self.film_self_attn(tgt2, latent)  # 注入潜变量
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        
        # ===== Cross-Attention + FiLM =====
        tgt2 = self.multihead_attn(tgt, memory, memory, **kwargs)[0]
        tgt2 = self.film_cross_attn(tgt2, latent)  # 再次注入
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        
        # ===== FFN (保持原样) =====
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        
        return tgt


class ALOHAStyleACTHead(nn.Module):
    """完全模仿ALOHA的ACT实现"""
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
        
        # ===== Query初始化(ALOHA方式) =====
        self.query_embed = nn.Parameter(torch.randn(horizon, hidden_dim))
        nn.init.xavier_uniform_(self.query_embed)
        
        # ===== 潜变量编码(使用多尺度上下文) =====
        self.context_pool = nn.AdaptiveAvgPool1d(1)
        self.latent_encoder = nn.Sequential(
            nn.Linear(hidden_dim + horizon * action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2)  # 输出mu和logvar
        )
        
        # ===== 构建带FiLM的Decoder =====
        self.decoder_layers = nn.ModuleList([
            LatentConditionedDecoderLayer(
                d_model=hidden_dim,
                nhead=nhead,
                latent_dim=latent_dim,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True
            )
            for _ in range(num_decoder_layers)
        ])
        
        # ===== 输出头 =====
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.pad_head = nn.Linear(hidden_dim, 1)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        action_targets=None,
        deterministic: bool = False
    ):
        B, L, D = hidden_states.shape
        device = hidden_states.device
        
        # ===== 1. 提取全局上下文 =====
        context = self.context_pool(hidden_states.transpose(1, 2))  # [B, D, 1]
        context = context.squeeze(-1)  # [B, D]
        
        # ===== 2. 编码潜变量 =====
        if action_targets is None:
            action_flat = torch.zeros(B, self.horizon * self.action_dim, device=device)
        else:
            action_onehot = torch.nn.functional.one_hot(
                torch.clamp(action_targets, min=0),
                num_classes=self.action_dim
            ).float()
            action_flat = action_onehot.reshape(B, -1)
        
        latent_input = torch.cat([context, action_flat], dim=-1)
        latent_stats = self.latent_encoder(latent_input)
        mu, logvar = torch.chunk(latent_stats, 2, dim=-1)
        
        # 重参数化
        if deterministic and action_targets is None:
            z = mu
        else:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        
        # ===== 3. 初始化Query(ALOHA方式:直接复制learnable embedding) =====
        queries = self.query_embed.unsqueeze(0).expand(B, -1, -1)  # [B, H, D]
        
        # ===== 4. 逐层Decoder解码(每层注入潜变量) =====
        memory_mask = (attention_mask == 0) if attention_mask is not None else None
        
        decoded = queries
        for layer in self.decoder_layers:
            decoded = layer(
                decoded,
                hidden_states,
                latent=z,  # 🔥 关键:每层都传入潜变量
                memory_key_padding_mask=memory_mask
            )
        
        # ===== 5. 输出 =====
        action_logits = self.action_head(decoded)
        pad_logits = self.pad_head(decoded).squeeze(-1)
        
        return {
            'plan': action_logits.reshape(B, -1),
            'plan_actions': action_logits,
            'pad_logits': pad_logits,
            'mu': mu,
            'logvar': logvar
        }


# ===== 对比测试 =====
if __name__ == "__main__":
    print("=" * 60)
    print("ALOHA风格ACT vs 原实现对比")
    print("=" * 60)
    
    B, L, H = 4, 2607, 16
    hidden = torch.randn(B, L, 768)
    actions = torch.randint(0, 9, (B, H))
    
    # 原实现问题示意
    print("\n❌ 原实现问题:")
    print("  1. Query初始化: query_embed + latent_hidden.unsqueeze(1)")
    print("     → 所有16个query几乎相同(只差一个广播的向量)")
    print("  2. 潜变量注入: 只在初始化时加一次")
    print("     → Decoder多层计算中潜变量信息逐渐衰减")
    
    # ALOHA方法
    print("\n✅ ALOHA方法:")
    print("  1. Query独立初始化: 16个完全不同的learnable vectors")
    print("  2. 潜变量注入: 在Decoder每一层通过FiLM动态调制")
    print("     → 保证潜变量信息在所有层都有效")
    
    model = ALOHAStyleACTHead()
    outputs = model(hidden, action_targets=actions)
    
    print(f"\n📊 输出验证:")
    print(f"  动作: {outputs['plan_actions'].shape}")
    print(f"  潜变量mu范围: [{outputs['mu'].min():.3f}, {outputs['mu'].max():.3f}]")
    print(f"  潜变量std: {torch.exp(0.5 * outputs['logvar']).mean():.3f}")
    
    # 检查Query多样性
    with torch.no_grad():
        q = model.query_embed
        norm_q = torch.nn.functional.normalize(q, dim=-1)
        sim = torch.matmul(norm_q, norm_q.T)
        offdiag = sim[~torch.eye(H, dtype=torch.bool)].mean().item()
        print(f"\n  Query相似度(非对角线): {offdiag:.4f}")
        print(f"  {'✅ 多样性优秀' if offdiag < 0.5 else '⚠️ 需要更多训练'}")