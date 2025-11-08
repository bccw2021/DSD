#!/bin/bash
# 优化的MPC GPT-2 自动化训练脚本
# 支持三种模式：efficient (效率优先) / accurate (精度优先) / balanced (平衡)
# 支持混合训练（知识蒸馏）

set -e

echo "=========================================="
echo "优化的 MPC GPT-2 自动化训练"
echo "=========================================="

# ===== 基础配置 =====
DATA_DIR="../collected_data"
BATCH_SIZE=4
GRADIENT_ACCUMULATION=8
EPOCHS=200
LR=1e-4
CONTEXT_LEN=2607
CHECKPOINT_DIR="checkpoints/optimized_mpc"

# ===== 模型模式选择 =====
# 可选值: efficient (部署用) / accurate (训练用) / balanced (推荐)
MODEL_MODE="balanced"

# ===== 混合训练配置 =====
HYBRID_TRAINING=true    # 启用知识蒸馏混合训练
# 混合训练流程：
#   - 教师模型 (accurate 模式): 精度优先，完整MPC
#   - 学生模型 (efficient 模式): 效率优先，轻量级推理
#   - 知识蒸馏: 学生学习教师的知识，最终部署学生模型

# ===== 优化参数 =====
USE_FOCAL_LOSS=true         # 使用Focal Loss (处理难样本)
GAMMA=2.0                   # Focal Loss参数 (越大越关注难样本)
LABEL_SMOOTHING=0.1         # 标签平滑度

# ===== 检查数据目录 =====
if [ ! -d "$DATA_DIR" ]; then
    echo "❌ 数据目录不存在: $DATA_DIR"
    echo "请设置正确的数据目录路径"
    exit 1
fi

echo "📂 数据目录: $DATA_DIR"
echo "🎯 模型模式: $MODEL_MODE"
echo ""
echo "🔧 训练参数:"
echo "   📊 Batch size: $BATCH_SIZE"
echo "   📈 梯度累积: $GRADIENT_ACCUMULATION"
echo "   🔄 总Epochs: $EPOCHS"
echo "   📉 学习率: $LR"
echo "   📏 上下文长度: $CONTEXT_LEN"
echo ""
echo "✨ 优化配置:"
if [ "$HYBRID_TRAINING" = "true" ]; then
    echo "   📚 混合训练: 启用"
    echo "      教师模型 (accurate): 完整MPC优化"
    echo "      学生模型 (efficient): 轻量级推理"
    echo "      知识蒸馏: 学生学习教师"
else
    echo "   📚 混合训练: 禁用"
fi
echo "   🎲 Focal Loss: $USE_FOCAL_LOSS (Gamma: $GAMMA)"
echo "   📝 标签平滑: $LABEL_SMOOTHING"
echo ""

# ===== 检查GPU =====
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ 未检测到NVIDIA GPU"
    exit 1
fi

GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)
echo "✅ 检测到 $GPU_COUNT 张GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# ===== 构建训练命令 =====
TRAINING_SCRIPT="train_optimized_mpc.py"

echo "=========================================="
echo "开始优化的MPC训练"
echo "=========================================="
echo ""

python3 $TRAINING_SCRIPT \
    --data-dir "$DATA_DIR" \
    --batch-size $BATCH_SIZE \
    --gradient-accumulation $GRADIENT_ACCUMULATION \
    --epochs $EPOCHS \
    --lr $LR \
    --context-len $CONTEXT_LEN \
    --model-mode $MODEL_MODE \
    --gamma $GAMMA \
    --label-smoothing $LABEL_SMOOTHING \
    $([ "$HYBRID_TRAINING" = "true" ] && echo "--hybrid-training") \
    $([ "$USE_FOCAL_LOSS" = "true" ] && echo "--use-focal-loss") \
    --checkpoint-dir "$CHECKPOINT_DIR"

# ===== 训练完成 =====
echo ""
echo "=========================================="
echo "✅ 训练完成"
echo "=========================================="

if [ -f "$CHECKPOINT_DIR/best.pt" ]; then
    echo "✅ 最佳模型已保存: $CHECKPOINT_DIR/best.pt"
    
    python3 - <<EOF
import torch
checkpoint = torch.load('$CHECKPOINT_DIR/best.pt', map_location='cpu')
print(f"\n📊 最佳模型信息:")
print(f"   - Epoch: {checkpoint.get('epoch', 'unknown')}")
print(f"   - 验证损失: {checkpoint.get('val_loss', 'unknown'):.4f}")
EOF
fi

echo ""
echo "📂 Checkpoint目录: $CHECKPOINT_DIR"
echo "📊 TensorBoard日志: logs/optimized_mpc"
echo ""
echo "💡 查看训练日志:"
echo "   tensorboard --logdir=logs/optimized_mpc --port 6006"
echo ""
echo "💡 使用训练好的模型:"
echo "   from models.gpt2_optimized_mpc import create_optimized_model"
echo "   model = create_optimized_model(mode='balanced')"
echo "   checkpoint = torch.load('$CHECKPOINT_DIR/best.pt')"
echo "   model.load_state_dict(checkpoint['model_state_dict'])"
echo ""
echo "💡 高效推理:"
echo "   model.eval()"
echo "   plan = model.efficient_predict(input_ids, use_cache=True)"
echo ""
echo "💡 三种模式对比:"
echo "   - efficient: 部署推理，速度快"
echo "   - accurate: 完整MPC，精度高"
echo "   - balanced: 推荐选择，兼顾性能和效率"
echo ""


