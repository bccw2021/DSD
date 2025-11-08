# GPT-2 ONNX 网络结构详细文档

基于 `bodyjim/models/gpt2.onnx` 的完整分析

---

## 📋 模型基本信息

| 属性 | 值 |
|------|-----|
| **ONNX IR版本** | 7 |
| **生产者** | PyTorch 2.3.0 |
| **ONNX版本** | 14 |
| **图名称** | main_graph |
| **总节点数** | 1,352 |
| **总参数量** | 104,903,217 (104.90M) |
| **参数个数** | 116 |

---

## 🔌 模型输入输出

### 输入

| 名称 | 类型 | 形状 | 说明 |
|------|------|------|------|
| **tokens** | INT64 | `[b, 2607]` | 输入token序列 |

- `b`: batch size（动态）
- `2607`: 固定序列长度
  - 2560个图像tokens (256帧 × 10 tokens/帧)
  - 16个轮速tokens
  - 16个动作tokens
  - 15个特殊tokens

### 输出

| 名称 | 类型 | 形状 | 说明 |
|------|------|------|------|
| **logits** | FLOAT | `[b, 2607, 1024]` | 语言模型输出 |
| **plan** | FLOAT | `[b, 144]` | 动作规划输出 |

**Plan输出解释**：
- `144 = 16 × 9`
- 16个时间步
- 每步9个动作类别的logits
- 使用时需要 reshape 为 `[b, 16, 9]`

---

## 🏗️ 网络架构

```
输入: tokens [b, 2607]
  ↓
┌─────────────────────────────────────┐
│ Embedding层                          │
├─────────────────────────────────────┤
│ • Token Embedding (wt_embedding)    │
│   - 权重: [1024, 768]               │
│   - 输出: [b, 2607, 768]            │
│                                      │
│ • Position Embedding (wp_embedding) │
│   - 权重: [2607, 768]               │
│   - 输出: [1, 2607, 768]            │
│                                      │
│ • 相加: token_emb + pos_emb         │
│   - 输出: [b, 2607, 768]            │
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ GPT-2 Transformer (12层)            │
├─────────────────────────────────────┤
│ 每层包含:                            │
│                                      │
│ 1. Multi-Head Attention             │
│    • LayerNorm                      │
│    • Q, K, V 投影 (c_attn)          │
│    • 12个注意力头                    │
│    • 输出投影 (c_proj)               │
│    • Residual连接                   │
│                                      │
│ 2. Feed-Forward MLP                 │
│    • LayerNorm                      │
│    • 扩展层 (c_fc): 768 → 3072      │
│    • GELU激活                       │
│    • 压缩层 (c_proj): 3072 → 768    │
│    • Residual连接                   │
│                                      │
│ 输出: [b, 2607, 768]                │
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ 双输出头                             │
├─────────────────────────────────────┤
│                                      │
│ ┌─────────────────┐                 │
│ │ LM Head         │                 │
│ │ • 线性层        │                 │
│ │   768 → 1024    │                 │
│ │ • 输出: logits  │                 │
│ │   [b,2607,1024] │                 │
│ └─────────────────┘                 │
│                                      │
│ ┌─────────────────┐                 │
│ │ Plan Head       │                 │
│ │ • 取最后token   │                 │
│ │   [b, 768]      │                 │
│ │ • MLP 1:        │                 │
│ │   768 → 3072    │                 │
│ │   GELU          │                 │
│ │   3072 → 768    │                 │
│ │ • MLP 2:        │                 │
│ │   768 → 3072    │                 │
│ │   GELU          │                 │
│ │   3072 → 768    │                 │
│ │ • 输出层:       │                 │
│ │   768 → 144     │                 │
│ │ • 输出: plan    │                 │
│ │   [b, 144]      │                 │
│ └─────────────────┘                 │
└─────────────────────────────────────┘
```

---

## 🔢 参数统计

### 总览

| 组件 | 参数量 | 占比 |
|------|--------|------|
| **Token Embedding** | 786,432 | 0.75% |
| **Position Embedding** | 2,002,176 | 1.91% |
| **Transformer (12层)** | ~89M | 84.8% |
| **LM Head** | ~786K | 0.75% |
| **Plan Head** | ~9.6M | 9.1% |
| **总计** | 104.90M | 100% |

### 关键权重

#### 1. Embedding层

```python
transformer.wt_embedding.weight: [1024, 768]  # 786,432 参数
transformer.wp_embedding.weight: [2607, 768]  # 2,002,176 参数
```

#### 2. Transformer层 (每层)

**Attention部分**：
```python
h.{i}.attn.bias: [1, 1, 2607, 2607]  # 6,796,449 参数（注意力mask）
h.{i}.attn.layer_norm.weight: [768]
h.{i}.attn.layer_norm.bias: [768]
h.{i}.attn.c_attn: [768, 2304]       # Q,K,V投影
h.{i}.attn.c_proj: [768, 768]        # 输出投影
```

**MLP部分**：
```python
h.{i}.mlp.layer_norm.weight: [768]
h.{i}.mlp.layer_norm.bias: [768]
h.{i}.mlp.c_fc: [768, 3072]          # 扩展层
h.{i}.mlp.c_proj: [3072, 768]        # 压缩层
```

#### 3. Plan Head

```python
plan_head.mlps.0.c_fc: [768, 3072]
plan_head.mlps.0.c_proj: [3072, 768]
plan_head.mlps.1.c_fc: [768, 3072]
plan_head.mlps.1.c_proj: [3072, 768]
plan_head.head: [768, 144]
```

---

## 🔧 操作节点分布

| 操作类型 | 数量 | 用途 |
|---------|------|------|
| **Constant** | 379 | 常量定义 |
| **Unsqueeze** | 145 | 维度扩展 |
| **Mul** | 123 | 乘法（LayerNorm, GELU等） |
| **Add** | 109 | 加法（Residual, Embedding等） |
| **MatMul** | 73 | 矩阵乘法（Attention, MLP等） |
| **ReduceMean** | 54 | 均值计算（LayerNorm） |
| **Gather** | 52 | 索引操作（Embedding） |
| **Concat** | 48 | 拼接 |
| **Reshape** | 48 | 形状变换 |
| **Transpose** | 48 | 转置（Attention） |
| **Div** | 39 | 除法（LayerNorm, Attention缩放） |
| **Softmax** | 12 | Attention权重归一化 |
| **Tanh** | 14 | GELU激活函数 |
| **Gemm** | 5 | 通用矩阵乘法 |
| **其他** | ~200 | 辅助操作 |

---

## 🎯 关键模块详解

### 1. Embedding层

**节点序列**：
```
tokens [b, 2607]
  ↓
/wt_embedding/Gather
  ← transformer.wt_embedding.weight [1024, 768]
  → token_emb [b, 2607, 768]
  
/Range → [0, 1, 2, ..., 2606]
  ↓
/wp_embedding/Gather
  ← transformer.wp_embedding.weight [2607, 768]
  → pos_emb [2607, 768]
  ↓
/Unsqueeze → pos_emb [1, 2607, 768]
  ↓
/Add (token_emb + pos_emb)
  → [b, 2607, 768]
```

### 2. Multi-Head Attention

**每层的Attention流程**：

```
输入 [b, 2607, 768]
  ↓
LayerNorm
  ↓
c_attn (MatMul + Split)
  → Q, K, V [b, 2607, 768]
  ↓
Reshape → [b, 12, 2607, 64]  # 12个头，每头64维
  ↓
Transpose → Q: [b, 12, 2607, 64]
            K: [b, 12, 64, 2607]
  ↓
MatMul(Q, K) → [b, 12, 2607, 2607]
  ↓
Scale (/ sqrt(64))
  ↓
Mask (加上attention bias)
  ↓
Softmax
  ↓
MatMul(attn_weights, V) → [b, 12, 2607, 64]
  ↓
Transpose + Reshape → [b, 2607, 768]
  ↓
c_proj (MatMul)
  ↓
Residual Add
  → [b, 2607, 768]
```

### 3. Feed-Forward MLP

**每层的MLP流程**：

```
输入 [b, 2607, 768]
  ↓
LayerNorm
  ↓
c_fc (MatMul)
  768 → 3072
  ↓
GELU激活
  x * 0.5 * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
  ↓
c_proj (MatMul)
  3072 → 768
  ↓
Residual Add
  → [b, 2607, 768]
```

### 4. Plan Head

**输出层流程**：

```
Transformer输出 [b, 2607, 768]
  ↓
取最后一个token
  → [b, 768]
  ↓
MLP Block 1:
  c_fc: 768 → 3072
  GELU
  c_proj: 3072 → 768
  Residual Add
  ↓
MLP Block 2:
  c_fc: 768 → 3072
  GELU
  c_proj: 3072 → 768
  Residual Add
  ↓
Output Layer (Gemm):
  768 → 144
  ↓
plan [b, 144]
```

**最后10个节点**（Plan Head输出）：
```
/plan_head/mlps.1/act/Mul_3      # GELU计算
/plan_head/mlps.1/act/Tanh       # GELU的tanh部分
/plan_head/mlps.1/act/Add_1      # GELU组合
/plan_head/mlps.1/act/Mul_4      # GELU最终输出
/plan_head/mlps.1/act/Mul_5      # GELU缩放
/plan_head/mlps.1/c_proj/Gemm    # MLP压缩层
/plan_head/Add_1                 # Residual连接
/plan_head/head/Gemm             # 最终输出层 → plan [b, 144]
```

---

## 📐 形状变换追踪

### 完整数据流

```python
# 输入
tokens: [b, 2607]  # INT64

# Embedding
token_emb: [b, 2607, 768]  # FLOAT
pos_emb: [1, 2607, 768]    # FLOAT
emb_sum: [b, 2607, 768]    # token_emb + pos_emb

# Transformer (每层)
# - Attention
attn_input: [b, 2607, 768]
qkv: [b, 2607, 2304]       # 768*3
q, k, v: [b, 2607, 768]
q_heads: [b, 12, 2607, 64]
k_heads: [b, 12, 64, 2607]
v_heads: [b, 12, 2607, 64]
attn_scores: [b, 12, 2607, 2607]
attn_output: [b, 12, 2607, 64]
attn_concat: [b, 2607, 768]

# - MLP
mlp_input: [b, 2607, 768]
mlp_hidden: [b, 2607, 3072]
mlp_output: [b, 2607, 768]

# 输出头
# - LM Head
lm_input: [b, 2607, 768]
logits: [b, 2607, 1024]

# - Plan Head
plan_input: [b, 768]       # 最后一个token
plan_mlp1: [b, 3072]
plan_mlp1_out: [b, 768]
plan_mlp2: [b, 3072]
plan_mlp2_out: [b, 768]
plan: [b, 144]
```

---

## 🔍 关键发现

### 1. 模型配置

- **架构**: GPT-2 Base
- **层数**: 12层
- **隐藏维度**: 768
- **注意力头数**: 12
- **头维度**: 64 (768/12)
- **MLP隐藏维度**: 3072 (4×768)
- **序列长度**: 2607（固定）
- **词表大小**: 1024

### 2. 特殊设计

**固定序列长度**：
- 不同于标准GPT-2的可变长度
- 专门为comma.ai的数据格式设计
- 2607 = 2560(图像) + 16(轮速) + 16(动作) + 15(特殊)

**双输出头**：
- LM Head: 用于语言建模（可选）
- Plan Head: 用于动作规划（核心）

**Plan Head设计**：
- 2层MLP + 残差连接
- 每层: 768 → 3072 → 768
- 最终输出: 768 → 144
- 输出144维 = 16步 × 9类

### 3. 注意力机制

**Causal Mask**：
```python
attn.bias: [1, 1, 2607, 2607]  # 下三角mask
# 确保每个位置只能看到之前的位置
```

**缩放因子**：
```python
scale = 1 / sqrt(64)  # 头维度的平方根
```

### 4. 激活函数

**GELU实现**（精确版）：
```python
GELU(x) = x * 0.5 * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
```

在ONNX中展开为多个操作：
- Mul, Add, Pow, Tanh, Constant等

---

## 📊 性能分析

### 计算复杂度

**每层Transformer**：
- Attention: O(b × 2607² × 768)
- MLP: O(b × 2607 × 768 × 3072)

**总计算量**（单次前向传播）：
- Attention: ~12 × 5.2B = 62.4B FLOPs
- MLP: ~12 × 15.5B = 186B FLOPs
- 总计: ~250B FLOPs

### 内存占用

**模型权重**：
- FP32: 104.9M × 4 = 419.6 MB
- FP16: 104.9M × 2 = 209.8 MB

**激活值**（batch=1）：
- 输入: 2607 × 8 = 20.9 KB
- Embedding: 2607 × 768 × 4 = 7.8 MB
- 每层激活: ~30 MB
- 总激活: ~400 MB (FP32)

---

## 🎯 使用建议

### 1. 输入准备

```python
# 输入格式
tokens = np.array([[...]], dtype=np.int64)  # [1, 2607]

# 确保序列长度正确
assert tokens.shape[1] == 2607
```

### 2. 输出处理

```python
# LM输出
logits = output['logits']  # [1, 2607, 1024]
next_token = np.argmax(logits[0, -1])  # 预测下一个token

# Plan输出
plan = output['plan']  # [1, 144]
plan_reshaped = plan.reshape(1, 16, 9)  # [1, 16, 9]
actions = np.argmax(plan_reshaped, axis=-1)  # [1, 16]

# 动作映射
action_names = ['W+D', 'W', 'W+A', 'D', '-', 'A', 'S+D', 'S', 'S+A']
predicted_actions = [action_names[a] for a in actions[0]]
```

### 3. 推理优化

**建议**：
- 使用FP16推理（减少内存和计算）
- 批处理多个样本
- 使用ONNX Runtime或TensorRT加速
- 考虑量化（INT8）

**示例**：
```python
import onnxruntime as ort

# 创建会话（GPU）
session = ort.InferenceSession(
    'gpt2.onnx',
    providers=['CUDAExecutionProvider']
)

# 推理
outputs = session.run(
    ['logits', 'plan'],
    {'tokens': tokens}
)
```

---

## 📝 总结

### 核心特点

1. ✅ **标准GPT-2架构** - 12层Transformer
2. ✅ **固定序列长度** - 2607 tokens
3. ✅ **双输出设计** - LM + Plan
4. ✅ **动作分类** - 16步 × 9类
5. ✅ **104.9M参数** - 适中规模

### 与标准GPT-2的区别

| 特性 | 标准GPT-2 | Comma.ai GPT-2 |
|------|-----------|----------------|
| 序列长度 | 可变(≤1024) | 固定2607 |
| 输出 | 单一LM | LM + Plan双输出 |
| 词表 | 50257 | 1024 |
| Position Emb | 1024 | 2607 |
| 用途 | 通用语言模型 | 自动驾驶规划 |

### 适用场景

- ✅ 自动驾驶动作规划
- ✅ 序列到序列预测
- ✅ 多模态输入处理（图像+传感器）
- ✅ 时序决策任务

---

**文档生成时间**: 2025-11-05  
**模型文件**: `bodyjim/models/gpt2.onnx`  
**分析工具**: `analyze_onnx.py`
