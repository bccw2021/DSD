#!/bin/bash
# 优化的MPC GPT-2 自动化训练脚本
# 支持三种模式：efficient (效率优先) / accurate (精度优先) / balanced (平衡)
# 支持混合训练（知识蒸馏）和断点继续训练

set -e

echo "=========================================="
echo "优化的 MPC GPT-2 自动化训练"
echo "=========================================="

# ===== 基础配置 =====
DATA_DIR="../collected_data"
BATCH_SIZE=16
GRADIENT_ACCUMULATION=32
EPOCHS=200
LR=1e-4
CONTEXT_LEN=2607
CHECKPOINT_DIR="checkpoints/optimized_mpc"

# ===== 模型模式选择 =====
# 可选值: efficient (部署用) / accurate (训练用) / balanced (推荐)
MODEL_MODE="balanced"

# ===== 混合训练配置 =====
HYBRID_TRAINING=false    # 启用知识蒸馏混合训练
# 混合训练流程：
#   - 教师模型 (accurate 模式): 精度优先，完整MPC
#   - 学生模型 (efficient 模式): 效率优先，轻量级推理
#   - 知识蒸馏: 学生学习教师的知识，最终部署学生模型

# ===== 优化参数 =====
USE_FOCAL_LOSS=true         # 使用Focal Loss (处理难样本)
GAMMA=2.0                   # Focal Loss参数 (越大越关注难样本)
LABEL_SMOOTHING=0.1         # 标签平滑度
BALANCED_SAMPLING=false     # 是否使用平衡采样 ✅ 新增

# ===== 预训练模型配置 =====
PRETRAINED_MODEL=""         # 预训练模型路径 (可选)
PRETRAINED_HF=""            # HuggingFace预训练模型 (可选)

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
echo "   🔄 平衡采样: $BALANCED_SAMPLING"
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

# ===== 检查checkpoint是否存在 =====
RESUME_FLAG=""
if [ -f "$CHECKPOINT_DIR/latest.pt" ]; then
    echo "🔍 发现已有checkpoint: $CHECKPOINT_DIR/latest.pt"
    echo ""
    
    # 显示checkpoint信息
    python3 - <<EOF
import torch
checkpoint = torch.load('$CHECKPOINT_DIR/latest.pt', map_location='cpu')
print(f"📊 Checkpoint信息:")
print(f"   - Epoch: {checkpoint.get('epoch', 'unknown')}")
print(f"   - 全局步数: {checkpoint.get('global_step', 'unknown')}")
print(f"   - 验证损失: {checkpoint.get('val_loss', 'unknown'):.4f}")
print(f"   - 最佳验证损失: {checkpoint.get('best_val_loss', 'unknown'):.4f}")
EOF
    
    echo ""
    read -p "是否从此checkpoint继续训练？ (y/n): " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        RESUME_FLAG="--resume $CHECKPOINT_DIR/latest.pt"
        echo "✅ 将从checkpoint继续训练"
    else
        echo "⚠️  将开始全新训练（旧checkpoint将被覆盖）"
        read -p "确定开始全新训练吗？ (y/n): " -n 1 -r
        echo ""
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "❌ 训练取消"
            exit 0
        fi
    fi
else
    echo "🆕 未发现checkpoint，将开始全新训练"
    RESUME_FLAG=""
fi

echo ""

# ===== 检查预训练模型 =====
PRETRAINED_FLAG=""
if [ -z "$RESUME_FLAG" ]; then
    # 只在全新训练时询问是否使用预训练
    echo "=========================================="
    echo "预训练模型配置（可选）"
    echo "=========================================="
    
    if [ -n "$PRETRAINED_MODEL" ] && [ -f "$PRETRAINED_MODEL" ]; then
        echo "✅ 发现预训练模型: $PRETRAINED_MODEL"
        read -p "是否加载预训练权重？ (y/n): " -n 1 -r
        echo ""
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            PRETRAINED_FLAG="--pretrained $PRETRAINED_MODEL"
            echo "✅ 将加载预训练权重"
        fi
    elif [ -n "$PRETRAINED_HF" ]; then
        echo "💡 将使用HuggingFace预训练模型: $PRETRAINED_HF"
        PRETRAINED_FLAG="--pretrained-hf $PRETRAINED_HF"
    else
        echo "💡 未配置预训练模型，将从头训练"
    fi
    echo ""
fi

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
    $([ "$BALANCED_SAMPLING" = "true" ] && echo "--balanced-sampling") \
    $RESUME_FLAG \
    $PRETRAINED_FLAG \
    --checkpoint-dir "$CHECKPOINT_DIR"

# ===== 训练完成 =====
echo ""
echo "=========================================="
echo "✅ 训练完成"
echo "=========================================="

# 显示最终checkpoint信息
if [ -f "$CHECKPOINT_DIR/best.pt" ]; then
    echo "✅ 最佳模型已保存: $CHECKPOINT_DIR/best.pt"
    
    python3 - <<EOF
import torch
checkpoint = torch.load('$CHECKPOINT_DIR/best.pt', map_location='cpu')
print(f"\n📊 最佳模型信息:")
print(f"   - Epoch: {checkpoint.get('epoch', 'unknown')}")
print(f"   - 验证损失: {checkpoint.get('val_loss', 'unknown'):.4f}")
print(f"   - 全局步数: {checkpoint.get('global_step', 'unknown')}")

config = checkpoint.get('config', {})
if config:
    print(f"\n📐 模型配置:")
    print(f"   - 模式: {config.get('mode', 'unknown')}")
    print(f"   - 输入词表: {config.get('vocab_size', 'unknown')}")
    print(f"   - 嵌入维度: {config.get('n_embd', 'unknown')}")
    print(f"   - Plan维度: {config.get('plan_dim', 'unknown')} (16步×9类)")
EOF
fi

echo ""
echo "📂 Checkpoint目录: $CHECKPOINT_DIR"
echo "📊 TensorBoard日志: logs/optimized_mpc"
echo ""
echo "💡 查看训练日志:"
echo "   tensorboard --logdir=logs/optimized_mpc --port 6006"
echo ""
echo "💡 继续训练（增加epochs）:"
echo "   1. 修改脚本中的 EPOCHS 参数"
echo "   2. 重新运行此脚本，选择从checkpoint继续"
echo ""
echo "💡 使用训练好的模型:"
echo "   from models.gpt2_optimized_mpc import create_optimized_model"
echo "   model = create_optimized_model(mode='balanced')"
echo "   checkpoint = torch.load('$CHECKPOINT_DIR/best.pt')"
echo "   model.load_state_dict(checkpoint['model_state_dict'])"
echo ""
echo "💡 推理接口:"
echo "   # 新推理接口 (推荐)"
echo "   plan = model.predict_plan(input_ids, reshape=True)  # [batch, 16, 9]"
echo "   # 旧推理接口 (兼容)"
echo "   plan = model.efficient_predict(input_ids, use_cache=True)"
echo ""
echo "💡 三种模式对比:"
echo "   - efficient: 部署推理，速度快"
echo "   - accurate: 完整MPC，精度高"
echo "   - balanced: 推荐选择，兼顾性能和效率"
echo ""


