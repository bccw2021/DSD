我来详细分析这三个模型设计的核心差异、当前问题以及可以从ALOHA借鉴的解决方案。

## 1. 核心架构对比

### ALOHA (policy.py)
```
输入流: qpos + 多摄像头图像
  ↓
CNN特征提取 (ResNet-18)
  ↓
DETR Transformer Encoder (对图像特征编码)
  ↓
DETR Transformer Decoder
  ├─ 学习的 Query Embeddings (learnable anchors)
  ├─ 训练时注入: 真实动作 → 后验 q(z|x,a)
  └─ 推理时: 从先验 p(z) 采样
  ↓
输出: 动作序列 [B, H, A]
```

### Your GPT2-ACT (gpt2_commaai_style.py)
```
输入流: Token序列 (历史轨迹编码)
  ↓
GPT-2 Transformer (自回归语言模型)
  ↓
取最后一个token hidden state
  ↓
ACTPlanHead
  ├─ latent_proj: concat(last_hidden + 真实动作GT) → mu/logvar
  ├─ learnable query_embed [H, 768] (固定模板)
  ├─ query += latent_hidden (注入潜变量)
  └─ TransformerDecoder(queries, refined_memory)
  ↓
输出: 动作序列 [B, H, A]
```

---

## 2. 关键问题诊断(基于日志)

### 🔴 问题1: Query多样性崩塌
```python
ACTPlanHead | query_offdiag=0.9991 | unique_ratio=0.0898
#              ↑ 16个query之间相似度高达99.91%
#                                    ↑ 只有8.98%的memory位置被激活
```

**原因分析:**
- **ALOHA方法**: Query embeddings是完全独立初始化的learnable parameters
- **你的实现**: 所有query共享同一个`latent_hidden`加偏置:
  ```python
  queries = self.query_embed + latent_hidden.unsqueeze(1)
  #         [H, 768]           [B, 1, 768] → 广播后所有query几乎相同
  ```

### 🔴 问题2: Memory信息瓶颈
```python
ACTPlanHead Debug → memory tail norms:
  batch mean=27.7112, std=0.0001  # 所有位置几乎完全一致!
```

**原因:**
1. **过度依赖最后一个token**: GPT-2的最后hidden state已经是整个序列的压缩
2. **Memory refinement没有引入差异**: 
   ```python
   refined_memory = hidden_states + self.memory_mlp(self.memory_ln(hidden_states))
   # MLP无法破坏GPT-2自回归造成的位置信息同质化
   ```

### 🔴 问题3: 潜变量未充分利用
```python
mu mean=-0.0260, logvar mean=0.0168  # 接近标准正态分布
kl_loss=6.7884  # KL惩罚过大,潜变量被"压扁"
```

**对比ALOHA:**
- ALOHA在**解码器每一层**都注入潜变量(通过style modulation)
- 你的实现只在query初始化时加一次,后续Transformer层无法感知

---

## 3. 从ALOHA借鉴的解决方案

### ✅ 方案A: 重新设计Query Injection机制---

### ✅ 方案B: 借鉴ALOHA的"Style Modulation"机制---

## 4. 训练策略改进建议---

## 总结

### 核心问题三句话概括:
1. **Query崩塌**: 你用广播方式让16个query几乎相同,ALOHA用16个独立learnable vectors
2. **潜变量衰减**: 你只在初始化时注入一次,ALOHA在每层Decoder都通过FiLM持续注入
3. **KL权重过大**: 你用固定0.05导致后验坍塌,ALOHA用渐进式0.0001→0.01

### 最快见效的3个修改(30分钟内):
```python
# 1. 修改Query初始化 (gpt2_commaai_style.py Line ~145)
- queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
- queries = queries + latent_hidden.unsqueeze(1)
+ self.query_embed = nn.Parameter(torch.randn(horizon, hidden_dim))
+ nn.init.xavier_uniform_(self.query_embed)
+ queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)

# 2. 降低KL权重 (train_commaai_style.py)
- parser.add_argument("--kl-weight", type=float, default=0.05)
+ parser.add_argument("--kl-weight", type=float, default=0.001)

# 3. 使用多尺度上下文 (替换单一最后token)
+ context = torch.cat([
+     hidden_states[:, -1, :],           # 最后token
+     hidden_states.mean(dim=1),         # 全局均值
+     hidden_states[:, -32:, :].mean(1)  # 近期均值
+ ], dim=-1)
```

重新训练后观察这些指标应该改善:
- `query_offdiag` 从0.9991降到<0.8
- `kl_loss` 从6.78降到<3.0
- `unique_ratio` 从0.08升到>0.2