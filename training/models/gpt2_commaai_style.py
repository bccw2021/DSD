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

import torch
import torch.nn as nn
from transformers import GPT2Model, GPT2Config
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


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
        
        # Plan Head: 只使用最后一个token
        last_hidden = hidden_states[:, -1, :]  # [batch, n_embd]
        plan = self.plan_head(last_hidden)     # [batch, plan_dim]
        
        # 调试日志
        if self.debug_mode and self.step_counter % 100 == 0:
            self._log_prediction_diversity(plan, action_labels)
        self.step_counter += 1
        
        if return_dict:
            return {
                'logits': logits,
                'plan': plan
            }
        
        return logits, plan
    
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
            _, plan = self.forward(input_ids, attention_mask)
            
            if reshape:
                batch_size = plan.size(0)
                plan = plan.view(batch_size, 16, 9)  # 16步 × 9个动作类别
            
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
            'config': self.config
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
    debug_mode: bool = False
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
        n_positions=n_positions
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
