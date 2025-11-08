# 🚗 Comma.ai风格GPT2模型 - 训练指南

完全对标comma.ai gpt2.onnx的训练流程

---

## 📋 目录

- [数据集兼容性](#数据集兼容性)
- [快速开始](#快速开始)
- [训练脚本说明](#训练脚本说明)
- [常见问题](#常见问题)

---

## 🔍 数据集兼容性

### ✅ `dataset.py` 与 `gpt2_comma_style.py` 完全兼容！

**数据集输出**:
```python
{
    'input_ids': [B, 2607],      # token序列
    'action_labels': [B, 16],    # 未来16个动作标签 (0-8)
    'attention_mask': [B, 2607]  # 注意力掩码
}
```

**模型输入**:
```python
model(
    tokens=input_ids,            # [B, 2607]
    attention_mask=attention_mask # [B, 2607]
)
```

**模型输出**:
```python
{
    'logits': [B, 2607, 1024],       # token预测（不使用）
    'plan': [B, 144],                # 动作规划（flatten）
    'plan_reshaped': [B, 16, 9],     # 动作规划（reshape）
    'action_ids': [B, 16],           # 预测的动作ID
    'decoded_actions': [B, 16, 2]    # 解码后的[ws,ad]
}
```

**损失计算**:
```python
# 使用plan_reshaped [B, 16, 9] 和 action_labels [B, 16]
plan_loss = CrossEntropyLoss(
    plan_reshaped.view(-1, 9),  # [B*16, 9]
    action_labels.view(-1)      # [B*16]
)
```

### 🎯 关键对应关系

| 组件 | 数据集 | 模型 | 说明 |
|------|--------|------|------|
| 输入序列 | `input_ids` [2607] | `tokens` [2607] | ✅ 直接对应 |
| 动作标签 | `action_labels` [16] | `plan_reshaped` [16, 9] | ✅ CrossEntropy对应 |
| 掩码 | `attention_mask` [2607] | `attention_mask` [2607] | ✅ 直接对应 |

---

## 🚀 快速开始

### 步骤1: 准备数据

确保数据目录结构如下：
```
collected_data/
├── train/
│   ├── trajectory_0000.npz
│   ├── trajectory_0001.npz
│   └── ...
└── val/
    ├── trajectory_0000.npz
    └── ...
```

每个`.npz`文件应包含：
```python
{
    'images': (T, H, W, 3),       # 原始图像
    'tokens': (T, 160),           # VQ-VAE编码的图像tokens
    'wheel_speeds': (T, 2),       # 轮速
    'actions': (T,)               # 动作ID (0-8)
}
```

### 步骤2: 运行自动化训练脚本

```bash
cd training
./training_comma_style.sh
```

脚本会自动：
1. ✅ 检查GPU数量
2. ✅ 检查数据目录
3. ✅ 检查是否有checkpoint（支持断点续训）
4. ✅ 询问是否使用预训练权重
5. ✅ 自动选择单GPU或多GPU分布式训练
6. ✅ 训练完成后显示最佳模型信息

### 步骤3: 查看训练日志

```bash
tensorboard --logdir=logs/comma_style --port 6006
```

---

## 📝 训练脚本说明

### 1. `train_comma_style.py` - Python训练脚本

**核心功能**:
- ✅ 支持分布式训练（DDP）
- ✅ 支持断点续训
- ✅ 梯度累积
- ✅ TensorBoard日志
- ✅ 自动保存最佳模型

**主要参数**:
```bash
python train_comma_style.py \
    --data-dir ../collected_data \    # 数据目录
    --model-size base \                # 模型规模 (base/medium/large)
    --vocab-size 1024 \                # 输入词表大小
    --output-vocab-size 1024 \         # 输出词表大小
    --batch-size 4 \                   # 每GPU批量大小
    --gradient-accumulation 64 \       # 梯度累积
    --epochs 80 \                      # 训练轮数
    --lr 1e-5 \                        # 学习率
    --context-len 2607 \               # 上下文长度
    --pretrained \                     # 使用预训练权重
    --resume checkpoints/latest.pt     # 从checkpoint恢复
```

**损失计算**:
```python
# 只关注动作预测（Plan Head）
loss = CrossEntropyLoss(plan_logits, action_labels)

# 不使用LM Head损失（lm_weight=0.0）
```

**准确率计算**:
```python
# Plan准确率 = 预测正确的动作 / 总动作数
plan_acc = (pred_actions == action_labels).float().mean()
```

### 2. `training_comma_style.sh` - Bash自动化脚本

**配置参数**（可修改）:
```bash
DATA_DIR="../collected_data"
MODEL_SIZE="base"
BATCH_SIZE=4
GRADIENT_ACCUMULATION=64
EPOCHS=80
LR=1e-5
CONTEXT_LEN=2607

# Comma.ai特定参数
VOCAB_SIZE=1024
OUTPUT_VOCAB_SIZE=1024
LM_WEIGHT=0.0      # 不关注LM loss
PLAN_WEIGHT=1.0    # 只关注动作预测
```

**自动化功能**:
1. 自动检测GPU数量
2. 自动选择单GPU/多GPU训练
3. 检测已有checkpoint并询问是否续训
4. 询问是否使用预训练权重
5. 训练完成后显示最佳模型信息

---

## 📊 训练监控

### TensorBoard指标

**训练指标**:
- `train/loss` - 总损失
- `train/plan_loss` - Plan预测损失
- `train/plan_acc` - Plan预测准确率
- `train/lr` - 学习率

**验证指标**:
- `val/loss` - 验证损失
- `val/plan_loss` - 验证Plan损失
- `val/plan_acc` - 验证Plan准确率

### 查看方式

```bash
# 启动TensorBoard
tensorboard --logdir=logs/comma_style --port 6006

# 在浏览器打开
open http://localhost:6006
```

---

## 🎯 训练流程

### 完整流程

```
1. 数据准备
   ├─ 收集轨迹数据 (bodyjim环境)
   ├─ 训练VQ-VAE编码器
   └─ 预处理数据（图像→tokens）

2. 训练Comma风格GPT2
   ├─ 运行 ./training_comma_style.sh
   ├─ 监控TensorBoard
   └─ 等待训练完成

3. 模型导出
   └─ 导出为ONNX格式
```

### 训练示例输出

```
==========================================
🚗 Comma.ai风格GPT2模型 - 自动化训练
==========================================

📂 数据目录: ../collected_data
🎯 模型大小: base
📊 Batch size: 4
📈 梯度累积: 64
🔄 总Epochs: 80
📉 学习率: 1e-5

✅ 检测到 2 张GPU
Tesla V100-SXM2-32GB, 32510 MiB
Tesla V100-SXM2-32GB, 32510 MiB

🆕 未发现checkpoint，将开始全新训练

💡 模型大小为 base，建议使用预训练权重
是否使用预训练GPT-2权重？ (y/n): y
✅ 将使用预训练权重

==========================================
开始训练
==========================================

创建模型...
✅ Comma.ai风格GPT2模型已创建
   - Transformer: 12层, 768维
   - Token Vocab: 1024
   - Output Vocab: 1024
   - Plan输出: 16×9 = 144

加载数据...
训练样本: 10000
验证样本: 2000

Epoch 0: 100%|████████| 2500/2500 [05:30<00:00, loss=2.1234, plan_acc=0.345, lr=1.0e-5]

Epoch 0:
  训练损失: 2.1234
  训练Plan准确率: 0.345
  验证损失: 2.0123
  验证Plan准确率: 0.378
  🎉 新的最佳模型！验证损失: 2.0123
  💾 已保存checkpoint: checkpoints/comma_style/best.pt
```

---

## 💡 常见问题

### Q1: dataset.py能直接用吗？

**A**: ✅ 可以！完全兼容。

`dataset.py` 的输出直接对应模型输入：
```python
batch = next(iter(train_loader))
# batch['input_ids'] → model(tokens=...)
# batch['action_labels'] → 用于计算plan loss
# batch['attention_mask'] → model(attention_mask=...)
```

### Q2: 需要修改dataset.py吗？

**A**: ❌ 不需要！

`dataset.py` 已经完美适配：
- ✅ 输出 `input_ids` [B, 2607]
- ✅ 输出 `action_labels` [B, 16] (0-8)
- ✅ 输出 `attention_mask` [B, 2607]

这正是 `gpt2_comma_style.py` 需要的格式。

### Q3: 有效批量大小怎么计算？

**A**: 
```
有效批量 = batch_size × num_gpus × gradient_accumulation

示例:
- batch_size=4
- num_gpus=2
- gradient_accumulation=64
- 有效批量 = 4 × 2 × 64 = 512
```

### Q4: 训练多久能完成？

**A**: 取决于数据量和GPU：

| 配置 | 10K样本 | 100K样本 |
|------|---------|----------|
| 1×V100 | ~2小时/epoch | ~20小时/epoch |
| 2×V100 | ~1小时/epoch | ~10小时/epoch |
| 4×V100 | ~30分钟/epoch | ~5小时/epoch |

建议训练80-100个epoch。

### Q5: 如何继续训练？

**A**: 
```bash
# 方法1: 重新运行脚本，会自动检测checkpoint
./training_comma_style.sh

# 方法2: 手动指定checkpoint
python train_comma_style.py \
    --data-dir ../collected_data \
    --resume checkpoints/comma_style/latest.pt \
    --epochs 100  # 增加总epoch数
```

### Q6: 损失函数是什么？

**A**: 
```python
# 只使用Plan Head的CrossEntropy损失
loss = CrossEntropyLoss(
    plan_logits,     # [B*16, 9]
    action_labels    # [B*16]
)

# 不使用LM Head损失（lm_weight=0.0）
# 因为comma.ai模型主要关注动作预测，不关注token预测
```

### Q7: 如何导出ONNX？

**A**: 训练完成后：
```bash
python tools/export_comma_style_to_onnx.py \
    checkpoints/comma_style/best.pt \
    -o gpt2_comma.onnx
```

### Q8: 预期的Plan准确率是多少？

**A**: 
- 随机baseline: ~11% (1/9)
- 训练初期: 20-30%
- 训练中期: 40-60%
- 训练后期: 70-85%
- 最终目标: >80%

---

## 🔧 自定义配置

### 修改训练参数

编辑 `training_comma_style.sh`:

```bash
# 减小批量（GPU内存不足时）
BATCH_SIZE=2
GRADIENT_ACCUMULATION=128  # 保持有效批量不变

# 增加学习率（数据量大时）
LR=5e-5

# 增加训练轮数
EPOCHS=150

# 使用更大的模型
MODEL_SIZE="medium"  # 或 "large"
```

### 修改损失权重

如果想同时训练LM Head和Plan Head：

```bash
# 在training_comma_style.sh中修改
LM_WEIGHT=0.1
PLAN_WEIGHT=1.0
```

---

## 📂 文件结构

```
training/
├── train_comma_style.py          # ⭐ Python训练脚本
├── training_comma_style.sh       # ⭐ Bash自动化脚本
├── models/
│   └── gpt2_comma_style.py       # 模型定义
├── data/
│   └── dataset.py                # 数据集（完全兼容）
├── tools/
│   └── export_comma_style_to_onnx.py  # ONNX导出
├── checkpoints/
│   └── comma_style/
│       ├── latest.pt             # 最新checkpoint
│       └── best.pt               # 最佳checkpoint
└── logs/
    └── comma_style/              # TensorBoard日志
```

---

## ✅ 检查清单

开始训练前确认：

- [ ] 数据已准备好（train/val split）
- [ ] 数据包含所有必需字段（images, tokens, wheel_speeds, actions）
- [ ] GPU可用（`nvidia-smi`）
- [ ] 已安装依赖（torch, transformers, tqdm, tensorboard）
- [ ] 有足够磁盘空间（checkpoint + logs）

开始训练：

```bash
cd training
./training_comma_style.sh
```

---

## 🎉 总结

- ✅ `dataset.py` **完全兼容** `gpt2_comma_style.py`
- ✅ 训练脚本 **开箱即用**
- ✅ 支持 **分布式训练**
- ✅ 支持 **断点续训**
- ✅ 自动化 **交互式配置**
- ✅ 完整的 **TensorBoard监控**

**下一步**: 运行 `./training_comma_style.sh` 开始训练！🚀

---

**最后更新**: 2025-11-05  
**作者**: AI Assistant  
**参考**: comma.ai gpt2.onnx

