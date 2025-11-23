# ACT训练策略对比与改进方案

## 1. 当前问题根源分析

### 从日志看到的症状
```
query_offdiag=0.9991  ← Query崩塌成同一个向量
unique_ratio=0.0898   ← 只激活9%的memory位置
kl_loss=6.7884        ← KL散度过大(标准ACT应该<2.0)
pad_acc=89.22%        ← Padding预测准确但无意义(模型在"猜测"padding模式)
```

### 根本原因对比表

| 维度 | ALOHA设计 | 你的实现 | 问题 |
|------|-----------|----------|------|
| **Query生成** | 16个独立learnable参数 | 同一个latent广播到16个位置 | Query无差异化 |
| **潜变量注入** | 每层Decoder都通过FiLM调制 | 只在Query初始化时加一次 | 信息衰减 |
| **Memory利用** | DETR encoder压缩视觉特征 | 直接用GPT-2的最后hidden state | 信息瓶颈 |
| **KL权重** | 动态退火(0.0001→0.01) | 固定0.05(过大) | 潜变量被压制 |

---

## 2. ALOHA的训练技巧

### 技巧1: KL散度渐进式约束
```python
# ALOHA的KL weight schedule
def get_kl_weight(epoch, total_epochs):
    """
    从几乎为0逐渐增加到0.01
    前50%训练:让模型先学会重建,不管潜变量分布
    后50%训练:逐步约束潜变量为标准正态
    """
    if epoch < total_epochs * 0.5:
        return 0.0001  # 几乎不惩罚
    else:
        progress = (epoch - total_epochs * 0.5) / (total_epochs * 0.5)
        return 0.0001 + progress * 0.0099  # 线性增长到0.01

# 修改你的训练循环
kl_weight = get_kl_weight(epoch, args.epochs)
loss = plan_loss + kl_weight * kl_loss + pad_weight * pad_loss
```

**原理:** 
- CVAE的训练困境:KL惩罚过早会导致"后验坍塌"(posterior collapse)
- 模型学会忽略潜变量,直接用deterministic路径完成任务
- 你的日志显示`mu≈0, logvar≈0`,正是这个问题

### 技巧2: 真实动作的注入时机
```python
# ALOHA训练时的ground truth使用
if training:
    # 前向传播时注入真实动作到编码器
    _, _, (mu, logvar) = model(qpos, image, actions=gt_actions)
    
    # 但解码器的输入是重参数化后的z,不是直接用gt_actions
    # 这样保证:
    #   1. 后验分布能看到目标(避免盲猜)
    #   2. 解码器仍需要"学习如何从z重建a"
```

**你的实现问题:**
```python
# gpt2_commaai_style.py Line ~150
latent_input = torch.cat([
    hidden_states[:, -1, :],  # 上下文
    prepared_targets.reshape(batch_size, -1)  # 真实动作直接拼接
], dim=-1)
```
这样做使得`latent_proj`会"偷懒":直接把动作信息复制到z,而不是学习有意义的压缩表示。

**改进方案:**
```python
# 分离后验编码器和先验编码器
class SplitLatentEncoder(nn.Module):
    def __init__(self, hidden_dim, action_dim, latent_dim):
        super().__init__()
        # 后验: q(z|x,a) - 训练时使用
        self.posterior = nn.Linear(hidden_dim + action_dim, latent_dim * 2)
        # 先验: p(z|x) - 推理时使用
        self.prior = nn.Linear(hidden_dim, latent_dim * 2)
    
    def forward(self, context, actions=None):
        if actions is not None:  # 训练
            stats = self.posterior(torch.cat([context, actions], -1))
        else:  # 推理
            stats = self.prior(context)
        return torch.chunk(stats, 2, dim=-1)  # mu, logvar
```

---

## 3. Memory Refinement改进

### 问题诊断
```
memory_offdiag=0.3663  ← 相邻token相似度过高
batch mean=27.7112, std=0.0001  ← 所有位置范数几乎相同
```

**原因:** GPT-2的因果mask + Layer Norm使得:
- 最后几个token已经"看遍"所有历史
- 早期token信息被多次混合,失去位置特异性

### ALOHA的做法: 不依赖序列的"最后位置"
```python
# ALOHA使用CNN提取图像特征后,直接作为memory
# 每个spatial location有不同的语义(左边、中间、右边)
memory = resnet_features.flatten(2).transpose(1, 2)  # [B, H*W, C]

# 而你的GPT-2最后token是"全局汇总",丢失了细节
```

### 改进方案: 显式建模位置差异
```python
class PositionAwareMemory(nn.Module):
    def __init__(self, hidden_dim, num_positions=2607):
        super().__init__()
        # 为每个位置学习一个"重要性向量"
        self.position_gates = nn.Parameter(torch.ones(num_positions, 1))
        self.refine = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
    
    def forward(self, hidden_states):
        # 对不同位置施加不同的权重
        weighted = hidden_states * torch.sigmoid(self.position_gates)
        refined = self.refine(weighted)
        return hidden_states + refined  # residual
```

---

## 4. 完整训练流程对比

### ALOHA训练伪代码
```python
for epoch in range(num_epochs):
    kl_weight = schedule_kl(epoch)  # 动态调整
    
    for batch in dataloader:
        # 编码图像 + 关节状态
        context = encoder(images, qpos)
        
        # 后验分布(用真实动作)
        mu_post, logvar_post = posterior_net(context, gt_actions)
        z = reparameterize(mu_post, logvar_post)
        
        # 解码
        pred_actions = decoder(z, context)
        
        # 损失
        l1_loss = (pred_actions - gt_actions).abs().mean()
        kl_loss = kl_divergence(mu_post, logvar_post)
        total_loss = l1_loss + kl_weight * kl_loss
        
        total_loss.backward()
```

### 你的训练应该改成
```python
for epoch in range(num_epochs):
    # 🔥 关键1: 动态KL权重
    kl_weight = 0.0001 if epoch < args.epochs // 2 else \
                0.0001 + (epoch - args.epochs // 2) / (args.epochs // 2) * 0.01
    
    for batch in dataloader:
        # 提取多尺度上下文(不只用最后token)
        context = extract_multiscale_context(gpt2_hidden_states)
        
        # 🔥 关键2: 分离后验和先验
        if training:
            mu, logvar = posterior_encoder(context, gt_actions_onehot)
        else:
            mu, logvar = prior_encoder(context)
        
        z = reparameterize(mu, logvar)
        
        # 🔥 关键3: 每层Decoder注入z
        queries = init_queries()  # 16个独立向量
        for layer in decoder_layers:
            queries = layer(queries, memory, latent=z)  # FiLM调制
        
        pred_actions = action_head(queries)
        
        # 损失(使用动态kl_weight)
        l1_loss = F.l1_loss(pred_actions, gt_actions_probs)
        kl_loss = compute_kl(mu, logvar)
        total_loss = l1_loss + kl_weight * kl_loss
```

---

## 5. 快速验证Checklist

运行训练前检查这些指标:

- [ ] **Query多样性**: `query_offdiag < 0.7` (越低越好)
- [ ] **Memory激活**: `unique_ratio > 0.3` (至少激活30%的位置)
- [ ] **KL散度**: `kl_loss < 2.0` (第一个epoch可以>5,但应该快速下降)
- [ ] **潜变量标准差**: `std(z) ≈ 1.0` (接近标准正态)
- [ ] **L1重建误差**: 单步`< 0.5`,多步`< 1.0` (取决于动作scale)

如果某项不达标,对应检查:
1. Query多样性差 → 用独立初始化或方案A
2. Memory激活低 → 改进上下文提取
3. KL过大 → 降低kl_weight并使用退火
4. 潜变量方差小 → 检查是否后验坍塌
5. L1误差高 → 增加decoder层数或hidden_dim

---

## 6. 推荐实施顺序

### 第一阶段(快速修复):
1. 立即修改KL weight: `0.05 → 0.001`
2. 使用独立Query初始化(替换广播方式)
3. 重新训练5个epoch观察`query_offdiag`是否下降

### 第二阶段(架构改进):
1. 实现FiLM层(参考方案B)
2. 添加多尺度上下文提取
3. 全量训练50 epochs,对比ALOHA基线

### 第三阶段(高级优化):
1. 实现KL退火schedule
2. 分离后验/先验编码器
3. 添加位置感知的Memory refinement

每个阶段都应该观察日志中的关键指标变化。