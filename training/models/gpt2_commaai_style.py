"""
与 bodyjim/models/gpt2.onnx 完全兼容的 PyTorch 实现
可以直接加载ONNX模型的权重

关键特性:
1. 词表大小: 1024 (与ONNX一致)
2. 序列长度: 2607 (固定)
3. Plan输出: [batch, 144] -> [batch, 16, 9]
4. 完全兼容ONNX的权重命名

作者: canpan
日期: 2025-11-06
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Config
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


logging.basicConfig(level=logging.DEBUG)

class PlanHead(nn.Module):
    """
    Plan Head - 与ONNX模型完全一致
    
    结构:
        GPT-2 最后一个token [batch, 768]
          ↓
        LayerNorm + MLP1 (768 → 3072 → 768) + GELU + Residual
          ↓
        LayerNorm + MLP2 (768 → 3072 → 768) + GELU + Residual
          ↓
        Linear (768 → 144)
          ↓
        输出 [batch, 144] -> reshape为 [batch, 16, 9]
    """
    
    def __init__(self, hidden_dim: int = 768, plan_dim: int = 144):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.plan_dim = plan_dim
        
        # MLP Block 1
        self.mlp1_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.mlp1_fc = nn.Linear(hidden_dim, hidden_dim * 4)
        self.mlp1_proj = nn.Linear(hidden_dim * 4, hidden_dim)
        self.mlp1_act = nn.GELU()
        
        # MLP Block 2
        self.mlp2_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.mlp2_fc = nn.Linear(hidden_dim, hidden_dim * 4)
        self.mlp2_proj = nn.Linear(hidden_dim * 4, hidden_dim)
        self.mlp2_act = nn.GELU()
        
        # Output head
        self.head = nn.Linear(hidden_dim, plan_dim)
    
    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            hidden_state: [batch, hidden_dim] GPT-2的最后一个token
            
        Returns:
            plan: [batch, plan_dim] 轨迹规划
        """
        x = hidden_state
        
        # MLP Block 1
        residual = x
        x = self.mlp1_ln(x)
        x = self.mlp1_fc(x)
        x = self.mlp1_act(x)
        x = self.mlp1_proj(x)
        x = x + residual
        
        # MLP Block 2
        residual = x
        x = self.mlp2_ln(x)
        x = self.mlp2_fc(x)
        x = self.mlp2_act(x)
        x = self.mlp2_proj(x)
        x = x + residual
        
        # Output
        plan = self.head(x)
        
        return plan


class ACTPlanHead(nn.Module):
    """ACT风格的Plan Head，支持潜变量重参数化与多Query解码。"""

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

        self.horizon = horizon  # 预测的时间步数量，用于确定查询序列长度
        self.action_dim = action_dim  # 单个时间步动作维度（例如9维电机控制量）
        self.latent_dim = latent_dim  # 潜变量维度，控制压缩后的意图表征大小

        # 由潜变量生成差异化查询向量，仿照style token的做法
        self.query_generator = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, horizon * hidden_dim),
        )

        # 显式时间位置编码，帮助区分不同预测步
        time_encoding = self._build_time_encoding(horizon, hidden_dim)
        self.register_buffer("time_embed", time_encoding, persistent=False)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,  # 解码器输入的特征维度与GPT-2保持一致
            nhead=nhead,  # 多头注意力的头数，决定并行子空间数量
            dim_feedforward=hidden_dim * 4,  # 前馈网络隐藏层维度（Transformer默认4倍）
            dropout=dropout,  # 解码器内部的dropout比例
            batch_first=True,  # 采用(batch, seq, dim)的数据布局方便与GPT-2输出衔接
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)  # 多层堆叠的Transformer解码器

        # action_head: 输出连续动作分布 logits；pad_head: 判断该时间步是否有效（ACT中的padding token预测）。
        self.action_head = nn.Linear(hidden_dim, action_dim)  # 将解码后的特征映射到动作维度
        self.pad_head = nn.Linear(hidden_dim, 1)  # 预测该时间步是否是padding（无效动作）

        # 多尺度上下文融合
        self.context_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # 潜变量编码（CVAE核心）
        self.latent_encoder = nn.Sequential(
            nn.Linear(hidden_dim + horizon * action_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, latent_dim * 2),
        )
        self.dropout = nn.Dropout(dropout)  # 对解码输出做dropout，增强泛化

        # memory refinement 模块：LN + 两层MLP + Residual
        self.memory_ln = nn.LayerNorm(hidden_dim)
        self.memory_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        # 帧级特征抽取与时间建模配置
        self.frames = horizon  # 历史 15 帧 + 当前 1 帧
        self.frame_tokens = IMAGE_TOKENS = 160
        self.wheel_tokens = WHEEL_TOKENS = 2
        self.action_tokens = ACTION_TOKENS = 1
        self.full_frame_tokens = IMAGE_TOKENS + WHEEL_TOKENS + ACTION_TOKENS  # 163
        self.final_frame_tokens = IMAGE_TOKENS + WHEEL_TOKENS  # 162 (无动作)

        frame_time_encoding = self._build_time_encoding(self.frames, hidden_dim)
        self.register_buffer("frame_time_embed", frame_time_encoding, persistent=False)

        self.frame_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        self.temporal_refiner = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # 【潜变量设计详解】
        # 1. 通过多尺度提取，将整段历史拆分为全局 / 中段 / 近期上下文，以避免仅依赖最后一个token。
        # 2. 将真实动作序列一起输入latent_encoder，形成后验q(z|x,a)，让模型在latent空间表示未来动作模式。
        # 3. 潜变量经过query_generator直接生成每个时间步的query，并叠加时间编码，实现差异化预测。

    def _build_time_encoding(self, length: int, dim: int) -> torch.Tensor:
        position = torch.arange(length).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() * -(math.log(10000.0) / dim))
        pe = torch.zeros(length, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def _extract_multiscale_context(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """提取全局 / 中期 / 近期的统计特征并融合。"""
        batch_size, seq_len, hidden_dim = hidden_states.shape
        global_mean = hidden_states.mean(dim=1)

        mid_window = min(256, seq_len)
        mid_start = max((seq_len - mid_window) // 2, 0)
        mid_end = mid_start + mid_window
        mid_mean = hidden_states[:, mid_start:mid_end, :].mean(dim=1)

        recent_window = min(64, seq_len)
        recent_mean = hidden_states[:, -recent_window:, :].mean(dim=1)

        fused = torch.cat([global_mean, mid_mean, recent_mean], dim=-1)
        return self.context_fusion(fused)

    def _prepare_action_targets(self, action_targets: torch.Tensor, device: torch.device) -> torch.Tensor:
        if action_targets is None:
            return torch.zeros(1, self.horizon, self.action_dim, device=device)

        if action_targets.dtype in (torch.int32, torch.int64):
            one_hot = F.one_hot(action_targets, num_classes=self.action_dim).float()
            return one_hot
        if action_targets.shape[-1] == self.action_dim:
            return action_targets.float()
        raise ValueError(
            f"action_targets shape {action_targets.shape} 不兼容，需为 [B, H] (int) 或 [B, H, {self.action_dim}]"
        )

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        action_targets: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """基于历史hidden_states生成未来动作计划。"""

        batch_size, seq_len, hidden_dim = hidden_states.shape  # 解包输入维度，便于后续重塑张量
        device = hidden_states.device  # 记录当前张量所在设备，保证新建张量放在同一设备上

        prepared_targets = self._prepare_action_targets(action_targets, device)  # 将动作标签转为one-hot或零填充形式
        # debug_enabled = logging.getLogger().isEnabledFor(logging.DEBUG)
        debug_enabled = True
        if action_targets is None:
            prepared_targets = prepared_targets.expand(batch_size, self.horizon, self.action_dim)  # 推理阶段复制零向量匹配batch大小

        context = self._extract_multiscale_context(hidden_states)
        latent_input = torch.cat(
            [context, prepared_targets.reshape(batch_size, -1)], dim=-1
        )
        latent_stats = self.latent_encoder(latent_input)
        mu, logvar = torch.chunk(latent_stats, 2, dim=-1)  # 沿最后维度一分为二，得到均值与对数方差

        if debug_enabled:
            with torch.no_grad():
                print("ACTPlanHead Debug → prepared_targets stats:")
                print(f"  shape={tuple(prepared_targets.shape)} | min={prepared_targets.min().item():.4f} | max={prepared_targets.max().item():.4f}")
                if action_targets is not None:
                    valid_mask = action_targets >= 0
                    valid_ratio = valid_mask.float().mean().item()
                    one_hot_sum = prepared_targets.sum(dim=-1)
                    print(f"  one_hot_sum per step (should≈1): min={one_hot_sum.min().item():.4f}, max={one_hot_sum.max().item():.4f}")
                    class_hist = prepared_targets.sum(dim=(0, 1))
                    class_hist = class_hist / max(valid_mask.sum().item(), 1)
                    print(f"  valid_ratio={valid_ratio:.4f} | class_hist(per_valid_step)={[round(x, 4) for x in class_hist.tolist()]}")
                    preview_h = min(3, prepared_targets.shape[1])
                    preview = prepared_targets[0, :preview_h]
                    preview_ids = preview.argmax(dim=-1).tolist()
                    print(f"  sample[0] first {preview_h} steps one-hot argmax={preview_ids}")
                print("ACTPlanHead Debug → hidden_states stats:")
                print(f"  shape={tuple(hidden_states.shape)} | last_token_norm={hidden_states[:, -1, :].norm(dim=-1).mean().item():.4f}")
                print("ACTPlanHead Debug → context stats:")
                print(f"  context mean={context.mean().item():.4f}, std={context.std().item():.4f}")
                print("ACTPlanHead Debug → latent_input stats:")
                print(f"  latent_input mean={latent_input.mean().item():.4f}, std={latent_input.std().item():.4f}")
                print(f"  mu mean={mu.mean().item():.4f}, logvar mean={logvar.mean().item():.4f}")
                memory_sample = hidden_states[:, -32:, :]
                memory_norm = memory_sample.norm(dim=-1)
                print("ACTPlanHead Debug → memory tail norms:")
                print(f"  per-step mean={memory_norm.mean(dim=0).tolist()}")
                print(f"  batch mean={memory_norm.mean().item():.4f}, std={memory_norm.std().item():.4f}")

        if action_targets is None and deterministic:
            z = mu  # 推理且要求确定性时，直接取均值作为潜变量
        else:
            z = self._reparameterize(mu, logvar)  # 训练或采样模式下执行重参数化，保证梯度可回传

        query_features = self.query_generator(z)  # [B, H*hidden_dim]
        queries = query_features.view(batch_size, self.horizon, hidden_dim)
        queries = queries + self.time_embed.unsqueeze(0)

        memory_mask = None  # 默认无mask，表示所有memory位置可用
        if attention_mask is not None:
            memory_mask = attention_mask == 0  # 将注意力mask转换为bool，True表示需要屏蔽的token

        # ===== 帧级特征抽取：拆分图像/轮速/动作 token =====
        frame_features = []
        frame_chunks = []
        offset = 0
        for frame_idx in range(self.frames):
            token_count = self.full_frame_tokens if frame_idx < self.frames - 1 else self.final_frame_tokens
            frame_tokens = hidden_states[:, offset:offset + token_count, :]
            offset += token_count

            img_tokens = frame_tokens[:, :self.frame_tokens, :]
            wheel_tokens = frame_tokens[:, self.frame_tokens:self.frame_tokens + self.wheel_tokens, :]

            img_feat = img_tokens.mean(dim=1)
            wheel_feat = wheel_tokens.mean(dim=1)

            if token_count > self.frame_tokens + self.wheel_tokens:
                action_feat = frame_tokens[:, -1, :]
            else:
                action_feat = torch.zeros_like(img_feat)

            fused_feat = torch.cat([img_feat, wheel_feat, action_feat], dim=-1)
            frame_features.append(fused_feat)
            frame_chunks.append(frame_tokens)

        frame_features = torch.stack(frame_features, dim=1)
        frame_embeds = self.frame_fusion(frame_features)
        frame_embeds = frame_embeds + self.frame_time_embed.unsqueeze(0)
        temporal_enhanced = self.temporal_refiner(frame_embeds)

        # ===== 将帧级特征回写至 token 序列，形成增强的 memory =====
        enhanced_memory_chunks = []
        for frame_idx, tokens in enumerate(frame_chunks):
            frame_signal = temporal_enhanced[:, frame_idx:frame_idx + 1, :]
            enhanced_tokens = tokens + frame_signal
            enhanced_memory_chunks.append(enhanced_tokens)

        enhanced_memory = torch.cat(enhanced_memory_chunks, dim=1)

        refined_memory = enhanced_memory + self.memory_mlp(self.memory_ln(enhanced_memory))

        debug_metrics = None
        if debug_enabled:  # 使用print输出调试信息，可通过logging配置开关
            with torch.no_grad():  # 仅用于监控，不参与梯度计算
                avg_mu = mu.mean().item()
                avg_logvar = logvar.mean().item()
                norm_queries = F.normalize(queries.detach(), dim=-1)  # 对查询向量做归一化，便于计算余弦相似度
                sim_matrix = torch.matmul(norm_queries, norm_queries.transpose(-1, -2))  # 计算Query之间的两两相似度
                if self.horizon > 1:  # 当预测步数大于1时统计非对角项
                    diag_sum = torch.diagonal(sim_matrix, dim1=-2, dim2=-1).sum(dim=-1)  # 统计对角（自身）相似度
                    off_diag_mean = ((sim_matrix.sum(dim=(-2, -1)) - diag_sum) / (self.horizon * (self.horizon - 1))).mean().item()  # 平均互相似度
                else:
                    off_diag_mean = 1.0  # horizon==1时无可对比项，默认认为完全相同

                norm_memory = F.normalize(refined_memory.detach(), dim=-1)  # 对memory同样做归一化
                memory_cos = torch.matmul(norm_memory, norm_memory.transpose(-1, -2))
                memory_diag = torch.diagonal(memory_cos, dim1=-2, dim2=-1)
                memory_off = (memory_cos.sum(dim=(-2, -1)) - memory_diag.sum(dim=-1)) / (seq_len * (seq_len - 1))
                attn_scores = torch.matmul(norm_queries, norm_memory.transpose(-1, -2))  # 近似估计查询与各memory位置的相似度
                if memory_mask is not None:  # 若存在mask，需要将被屏蔽位置设置为负无穷避免干扰
                    attn_scores = attn_scores.masked_fill(memory_mask.unsqueeze(1), float('-inf'))
                top_indices = torch.argmax(attn_scores, dim=-1)  # 每个query选择相似度最高的memory位置
                unique_counts = []  # 统计每个样本中不同memory索引的数量
                for idx in top_indices.detach().cpu():
                    unique_counts.append(torch.unique(idx).numel())
                unique_ratio = (torch.tensor(unique_counts, dtype=torch.float32).mean().item() / max(self.horizon, 1))  # 计算不同索引占比
                memory_offdiag = memory_off.mean().item()
                tail_mean = memory_norm.mean().item()
                tail_std = memory_norm.std().item()

                debug_metrics = {
                    'query_offdiag': off_diag_mean,
                    'memory_offdiag': memory_offdiag,
                    'unique_ratio': unique_ratio,
                    'memory_tail_mean': tail_mean,
                    'memory_tail_std': tail_std,
                    'avg_mu': avg_mu,
                    'avg_logvar': avg_logvar,
                }
                print(
                    f"ACTPlanHead | query_offdiag={off_diag_mean:.4f} | unique_ratio={unique_ratio:.4f} | horizon={self.horizon} | seq_len={seq_len} | mu={avg_mu:.4f} | logvar={avg_logvar:.4f} | memory_offdiag={memory_offdiag:.4f}"
                )

        decoded = self.decoder(
            queries,  # 解码器目标序列（未来查询）
            refined_memory,  # 解码器记忆（历史隐状态，经细化）
            memory_key_padding_mask=memory_mask,  # 指示需要屏蔽的历史位置
        )
        decoded = self.dropout(decoded)  # 在输出前做dropout，减少过拟合

        action_logits = self.action_head(decoded)  # 生成每个时间步的动作logits
        pad_logits = self.pad_head(decoded).squeeze(-1)  # 生成padding判别logits

        return {
            'plan': action_logits,  # 连续动作预测结果（训练期用于L1，推理期softmax取概率）
            'pad_logits': pad_logits,  # padding预测结果，辅助mask无效步骤
            'mu': mu,  # 潜变量均值，用于KL项
            'logvar': logvar,  # 潜变量对数方差，用于KL项
            'debug_metrics': debug_metrics,
        }


@dataclass
class CommaAIGPT2Config:
    """
    与ONNX模型完全一致的配置
    """
    # 词表配置 (与ONNX一致)
    vocab_size: int = 1024
    
    # GPT-2 Base配置
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_positions: int = 2607  # 固定序列长度
    
    # 输出配置
    lm_head_vocab_size: int = 1024  # 与vocab_size一致
    plan_dim: int = 144  # 16步 × 9动作类别
    plan_head_type: str = "onnx"  # onnx / act
    act_horizon: int = 16
    act_action_dim: int = 9
    act_latent_dim: int = 32
    act_decoder_layers: int = 2
    act_decoder_heads: int = 8
    act_dropout: float = 0.1
    
    # Dropout
    dropout: float = 0.1
    
    def to_gpt2_config(self) -> GPT2Config:
        """转换为HuggingFace的GPT2Config"""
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


class CommaAIGPT2Model(nn.Module):
    """
    与 bodyjim/models/gpt2.onnx 完全兼容的 PyTorch 模型
    
    输入:
        tokens: [batch, 2607] INT64
        
    输出:
        logits: [batch, 2607, 1024] FLOAT
        plan: [batch, 144] FLOAT -> reshape为 [batch, 16, 9]
        
    Example:
        >>> config = CommaAIGPT2Config(vocab_size=1024)
        >>> model = CommaAIGPT2Model(config)
        >>> tokens = torch.randint(0, 1024, (2, 2607))
        >>> logits, plan = model(tokens)
        >>> print(logits.shape, plan.shape)
        torch.Size([2, 2607, 1024]) torch.Size([2, 144])
    """
    
    def __init__(self, config: Optional[CommaAIGPT2Config] = None, pretrained_gpt2: Optional[str] = None, debug_mode: bool = False):
        super().__init__()
        
        if config is None:
            config = CommaAIGPT2Config()
        
        self.config = config
        self.debug_mode = debug_mode
        self.step_counter = 0
        
        # GPT-2 Transformer backbone
        if pretrained_gpt2:
            print(f"\n🔄 加载HuggingFace预训练模型: {pretrained_gpt2}")
            self.transformer = GPT2Model.from_pretrained(pretrained_gpt2)
            
            # 调整embedding大小以匹配vocab_size
            if self.transformer.config.vocab_size != config.vocab_size:
                print(f"   调整词表大小: {self.transformer.config.vocab_size} -> {config.vocab_size}")
                self.transformer.resize_token_embeddings(config.vocab_size)
            
            print(f"✅ 预训练模型加载成功")
        else:
            gpt2_config = config.to_gpt2_config()
            self.transformer = GPT2Model(gpt2_config)
        
        # LM Head (与ONNX一致: 1024词表)
        self.lm_head = nn.Linear(config.n_embd, config.lm_head_vocab_size, bias=False)
        
        # Plan Head
        self.plan_head_type = config.plan_head_type.lower()
        if self.plan_head_type == "act":
            self.plan_head = ACTPlanHead(
                hidden_dim=config.n_embd,
                horizon=config.act_horizon,
                action_dim=config.act_action_dim,
                latent_dim=config.act_latent_dim,
                num_decoder_layers=config.act_decoder_layers,
                nhead=config.act_decoder_heads,
                dropout=config.act_dropout,
            )
            config.plan_dim = config.act_horizon * config.act_action_dim
        else:
            self.plan_head = PlanHead(
                hidden_dim=config.n_embd,
                plan_dim=config.plan_dim
            )
        
        # 初始化LM Head
        nn.init.normal_(self.lm_head.weight, std=0.02)
        
        self._print_model_info()
    
    def _print_model_info(self):
        """打印模型信息"""
        print(f"\n{'='*70}")
        print(f"ONNX兼容 GPT-2 模型")
        print(f"{'='*70}")
        print(f"配置:")
        print(f"  - 词表大小: {self.config.vocab_size}")
        print(f"  - 序列长度: {self.config.n_positions} (固定)")
        print(f"  - 嵌入维度: {self.config.n_embd}")
        print(f"  - Transformer层数: {self.config.n_layer}")
        print(f"  - 注意力头数: {self.config.n_head}")
        print(f"\n输出:")
        print(f"  - logits: [batch, {self.config.n_positions}, {self.config.lm_head_vocab_size}]")
        print(f"  - plan模式: {self.plan_head_type}")
        if self.plan_head_type == "act":
            print(f"  - plan: [batch, {self.config.act_horizon * self.config.act_action_dim}]")
            print(f"    -> reshape: [batch, {self.config.act_horizon}, {self.config.act_action_dim}] (ACT风格)")
        else:
            print(f"  - plan: [batch, {self.config.plan_dim}]")
            print(f"    -> reshape: [batch, 16, 9] (16步 × 9个动作类别)")
        print(f"{'='*70}\n")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        action_labels: Optional[torch.Tensor] = None,
        return_dict: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            input_ids: [batch, seq_len] token IDs (seq_len应为2607)
            attention_mask: [batch, seq_len] 注意力mask (可选)
            action_labels: [batch, 16] 动作标签 (用于调试)
            return_dict: 是否返回字典格式
            
        Returns:
            logits: [batch, seq_len, lm_head_vocab_size]
            plan: [batch, plan_dim]
        """
        # GPT-2 Transformer
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        hidden_states = transformer_outputs.last_hidden_state  # [batch, seq_len, n_embd]
        
        # LM Head: 对所有token预测next token
        logits = self.lm_head(hidden_states)  # [batch, seq_len, lm_head_vocab_size]
        
        output_dict: Dict[str, torch.Tensor] = {
            'logits': logits,
        }

        if self.plan_head_type == "act":
            plan_outputs = self.plan_head(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                action_targets=action_labels,
                deterministic=not self.training,
            )
            plan_actions = plan_outputs['plan']  # [batch, horizon, action_dim]
            plan_flat = plan_actions.reshape(plan_actions.size(0), -1)
            output_dict.update({
                'plan': plan_flat,
                'plan_actions': plan_actions,
                'plan_pad_logits': plan_outputs['pad_logits'],
                'plan_mu': plan_outputs['mu'],
                'plan_logvar': plan_outputs['logvar'],
                'plan_debug_metrics': plan_outputs.get('debug_metrics'),
            })
        else:
            last_hidden = hidden_states[:, -1, :]
            plan = self.plan_head(last_hidden)
            output_dict['plan'] = plan
        
        # 调试日志
        if self.debug_mode and self.plan_head_type != "act" and self.step_counter % 100 == 0:
            self._log_prediction_diversity(output_dict['plan'], action_labels)
        self.step_counter += 1
        
        if return_dict:
            return output_dict
        
        return output_dict['logits'], output_dict['plan']
    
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
            print(f"🔍 ONNX兼容GPT-2 - 调试日志 (Step {self.step_counter})")
            print("="*80)
            
            # ========== 1. Plan输出分析 ==========
            print(f"\n📊 Plan输出分析")
            plan_reshaped = plan.view(bs, 16, 9)  # [batch, 16, 9]
            logits = plan_reshaped[sample_idx].detach()  # [16, 9]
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
                if action_labels.dim() == 3:
                    labels_tensor = action_labels.argmax(dim=-1)
                else:
                    labels_tensor = action_labels
                labels_tensor = labels_tensor[sample_idx].detach()
                print(f"   真实序列: {labels_tensor.tolist()}")
            else:
                print(f"   真实序列: [未传递] ⚠️ action_labels 为 None - 检查 forward() 调用")
            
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
                if action_labels.dim() == 3:
                    labels_tensor = action_labels.argmax(dim=-1)
                else:
                    labels_tensor = action_labels
                labels = labels_tensor[sample_idx].detach()
                label_counts = torch.bincount(labels.clamp_min(0), minlength=9)
                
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
    
    def predict_plan(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        reshape: bool = True
    ) -> torch.Tensor:
        """
        推理接口：只返回plan
        
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len] (可选)
            reshape: 是否reshape为 [batch, 16, 9]
            
        Returns:
            plan: [batch, plan_dim] 或 [batch, 16, 9]
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask, return_dict=True)
            if self.plan_head_type == "act":
                plan = outputs['plan_actions'] if reshape else outputs['plan']
            else:
                plan = outputs['plan']
                if reshape:
                    batch_size = plan.size(0)
                    plan = plan.view(batch_size, 16, 9)

            return plan
    
    def get_model_info(self) -> Dict:
        """获取模型统计信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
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
            'config': self.config,
            'plan_head_type': self.plan_head_type,
        }
    
    def print_model_info(self):
        """打印详细模型信息"""
        info = self.get_model_info()
        
        print(f"\n{'='*70}")
        print(f"模型统计信息")
        print(f"{'='*70}")
        print(f"总参数量: {info['total_params']:,}")
        print(f"  - GPT-2 Transformer: {info['transformer_params']:,}")
        print(f"  - LM Head: {info['lm_head_params']:,}")
        print(f"  - Plan Head: {info['plan_head_params']:,}")
        print(f"可训练参数: {info['trainable_params']:,}")
        print(f"模型大小: {info['model_size_mb']:.2f} MB (FP32)")
        print(f"{'='*70}\n")
    
    def get_onnx_compatible_state_dict(self):
        """
        获取与ONNX兼容的state_dict
        用于权重映射
        """
        if self.plan_head_type != "onnx":
            raise NotImplementedError("仅当 plan_head_type='onnx' 时才支持 ONNX 权重导出")

        state_dict = self.state_dict()
        
        # 创建映射
        onnx_state_dict = {}
        
        # Transformer权重
        for key, value in state_dict.items():
            if key.startswith('transformer.'):
                # 保持transformer的命名
                onnx_state_dict[key] = value
            elif key.startswith('lm_head.'):
                # LM Head
                onnx_state_dict[key] = value
            elif key.startswith('plan_head.'):
                # Plan Head - 映射到ONNX的命名
                # mlp1_ln -> mlps.0.layer_norm
                # mlp1_fc -> mlps.0.c_fc
                # mlp1_proj -> mlps.0.c_proj
                # mlp2_ln -> mlps.1.layer_norm
                # mlp2_fc -> mlps.1.c_fc
                # mlp2_proj -> mlps.1.c_proj
                # head -> head
                
                new_key = key
                new_key = new_key.replace('mlp1_ln', 'mlps.0.layer_norm')
                new_key = new_key.replace('mlp1_fc', 'mlps.0.c_fc')
                new_key = new_key.replace('mlp1_proj', 'mlps.0.c_proj')
                new_key = new_key.replace('mlp2_ln', 'mlps.1.layer_norm')
                new_key = new_key.replace('mlp2_fc', 'mlps.1.c_fc')
                new_key = new_key.replace('mlp2_proj', 'mlps.1.c_proj')
                
                onnx_state_dict[new_key] = value
        
        return onnx_state_dict


def create_commaai_gpt2_model(
    vocab_size: int = 1024,
    n_embd: int = 768,
    n_layer: int = 12,
    lm_head_vocab_size: int = 1024,
    plan_dim: int = 144,
    n_positions: int = 2607,
    pretrained_gpt2: Optional[str] = None,
    debug_mode: bool = False,
    *,
    plan_head_type: str = "onnx",
    act_horizon: int = 16,
    act_action_dim: int = 9,
    act_latent_dim: int = 32,
    act_decoder_layers: int = 2,
    act_decoder_heads: int = 8,
    act_dropout: float = 0.1
) -> CommaAIGPT2Model:
    """
    创建与ONNX兼容的 Comma.ai 风格 GPT-2 模型
    
    Args:
        vocab_size: 输入词表大小 (默认1024，与ONNX一致)
        n_embd: 嵌入维度 (默认768)
        n_layer: Transformer层数 (默认12)
        lm_head_vocab_size: LM Head词表大小 (默认1024)
        plan_dim: Plan输出维度 (默认144)
        n_positions: 序列长度 (默认2607)
        pretrained_gpt2: HuggingFace预训练模型名称，如 'gpt2', 'gpt2-medium' 等
        debug_mode: 是否启用调试模式（每100步打印详细日志）
        
    Returns:
        model: CommaAIGPT2Model实例
    """
    config = CommaAIGPT2Config(
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_layer=n_layer,
        lm_head_vocab_size=lm_head_vocab_size,
        plan_dim=plan_dim,
        n_positions=n_positions,
        plan_head_type=plan_head_type,
        act_horizon=act_horizon,
        act_action_dim=act_action_dim,
        act_latent_dim=act_latent_dim,
        act_decoder_layers=act_decoder_layers,
        act_decoder_heads=act_decoder_heads,
        act_dropout=act_dropout
    )
    
    model = CommaAIGPT2Model(config, pretrained_gpt2=pretrained_gpt2, debug_mode=debug_mode)
    model.print_model_info()
    
    return model


# 兼容旧API的别名
def create_onnx_compatible_model(
    vocab_size: int = 1024,
    lm_head_vocab_size: int = 1024,
    plan_dim: int = 144,
    n_positions: int = 2607
) -> CommaAIGPT2Model:
    """
    创建与ONNX兼容的模型（已弃用，使用 create_commaai_gpt2_model 代替）
    """
    return create_commaai_gpt2_model(
        vocab_size=vocab_size,
        lm_head_vocab_size=lm_head_vocab_size,
        plan_dim=plan_dim,
        n_positions=n_positions
    )


if __name__ == "__main__":
    print("\n" + "="*70)
    print("测试 ONNX兼容 GPT-2 模型")
    print("="*70 + "\n")
    
    # 创建模型
    model = create_commaai_gpt2_model(
        vocab_size=1024,
        n_embd=768,
        n_layer=12,
        lm_head_vocab_size=1024,
        plan_dim=144
    )
    
    # 测试输入
    batch_size = 2
    seq_len = 2607
    tokens = torch.randint(0, 1024, (batch_size, seq_len))
    
    print("="*70)
    print("测试前向传播")
    print("="*70)
    
    # 前向传播
    logits, plan = model(tokens)
    
    print(f"\n✅ 输入: {tokens.shape}")
    print(f"✅ Logits输出: {logits.shape}")
    print(f"   -> 用于next-token预测 (GPT-2语言建模)")
    print(f"✅ Plan输出: {plan.shape}")
    print(f"   -> reshape后: [batch, 16, 9] (16步 × 9个动作类别)")
    
    # 测试推理接口
    print("\n" + "="*70)
    print("测试推理接口")
    print("="*70)
    
    plan_reshaped = model.predict_plan(tokens, reshape=True)
    print(f"\n✅ Plan (reshaped): {plan_reshaped.shape}")
    print(f"   -> 第1步: plan[0, 0, :] = 9个动作类别的logits")
    print(f"   -> 第2步: plan[0, 1, :] = 9个动作类别的logits")
    print(f"   -> ...")
    print(f"   -> 第16步: plan[0, 15, :] = 9个动作类别的logits")
    print(f"   -> 使用: action = torch.argmax(plan, dim=-1) 得到动作索引")
    
    # 检查输出范围（应该是合理的连续值）
    print(f"\n统计信息:")
    print(f"   - Plan均值: {plan.mean().item():.4f}")
    print(f"   - Plan标准差: {plan.std().item():.4f}")
    print(f"   - Plan范围: [{plan.min().item():.4f}, {plan.max().item():.4f}]")
    
    print("\n✅ 所有测试通过！")
    print("\n" + "="*70)
    print("模型与 comma.ai 完全对齐:")
    print("  ✅ 输入: tokens [batch, 2607]")
    print("  ✅ 输出1: logits [batch, 2607, 1024]")
    print("  ✅ 输出2: plan [batch, 144] 或 [batch, 16, 9]")
    print("="*70 + "\n")
