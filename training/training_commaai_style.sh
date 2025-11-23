#!/bin/bash
# Comma.ai 风格 GPT-2 自动化训练脚本
# 支持初次训练和断点续训

set -e

echo "=========================================="
echo "Comma.ai 风格 GPT-2 自动化训练"
echo "=========================================="

# ===== 配置参数 =====
DATA_DIR="../collected_data"
BATCH_SIZE=16
GRADIENT_ACCUMULATION=32
EPOCHS=380
LR=1e-5
CONTEXT_LEN=2607
CHECKPOINT_DIR="checkpoints/comma_style"

# 模型配置（与ONNX模型保持一致）
VOCAB_SIZE=1024        # 输入词表大小（ONNX模型: 1024）
LM_VOCAB_SIZE=1024     # LM Head输出大小（ONNX模型: 1024）
N_EMBD=768             # 嵌入维度（ONNX模型: 768）
N_LAYER=12             # Transformer层数（ONNX模型: 12）
N_HEAD=12              # 注意力头数（ONNX模型: 12）
N_POSITIONS=2607       # 序列长度（ONNX模型: 2607，固定）
PLAN_DIM=144           # Plan输出维度（16步×9类: 144，固定）
DROPOUT=0.1            # Dropout比例（ONNX模型: 0.1）

# ACT 计划头配置
PLAN_HEAD_TYPE="onnx"        # 计划头类型：onnx / act
ACT_HORIZON=16               # ACT预测步数
ACT_ACTION_DIM=9             # 动作维度
ACT_LATENT_DIM=32            # 潜变量维度
ACT_DECODER_LAYERS=2         # 解码层数
ACT_DECODER_HEADS=8          # 解码头数
ACT_DROPOUT=0.1              # 解码器dropout

# ACT 损失项权重
KL_WEIGHT=0.05               # KL散度权重 0.1
PAD_WEIGHT=0.1               # padding判别权重

# Loss权重
LM_WEIGHT=0.1          # 语言建模loss权重（0表示不训练LM）
PLAN_WEIGHT=1.5        # 动作预测loss权重 1.0

# ✨ 改进优化参数（用于解决低准确率问题）
USE_FOCAL_LOSS=true         # 是否使用Focal Loss (true/false)
GAMMA=0.5                   # Focal Loss的gamma参数 (越大越关注难样本)
LABEL_SMOOTHING=0.1         # 标签平滑度 (0.0-1.0, 0.1推荐)
BALANCED_SAMPLING=true      # 是否使用平衡采样 (true/false)

# 预训练模型配置（优先级：混合权重 > 自己的 > HuggingFace）
HYBRID_WEIGHTS="/autodl-fs/data/gpt2_driver/training/checkpoints/comma_style"      # 混合权重文件，如: "../canpan_model/pytorch_hybrid_loaded.pt" ⭐ 推荐
PRETRAINED_HF=""       # HuggingFace预训练模型，如: "gpt2", "gpt2-medium"
PRETRAINED_MODEL=""    # 自己的预训练模型，如: "checkpoints/gpt2_distributed/pytorch_model.bin"

# ===== 检查数据目录 =====
if [ ! -d "$DATA_DIR" ]; then
    echo "❌ 数据目录不存在: $DATA_DIR"
    echo "请设置正确的数据目录路径"
    exit 1
fi

echo "📂 数据目录: $DATA_DIR"
echo "🎯 模型类型: Comma.ai风格 (LM Head + Plan Head)"
echo ""
echo "🔧 训练参数:"
echo "   📊 Batch size: $BATCH_SIZE"
echo "   📈 梯度累积: $GRADIENT_ACCUMULATION"
echo "   🔄 总Epochs: $EPOCHS"
echo "   📉 学习率: $LR"
echo "   📏 上下文长度: $CONTEXT_LEN"
echo ""
echo "🧠 模型架构（与ONNX模型保持一致）:"
echo "   📐 输入词表: $VOCAB_SIZE (ONNX: 1024)"
echo "   📐 LM Head词表: $LM_VOCAB_SIZE (ONNX: 1024)"
echo "   📐 嵌入维度: $N_EMBD (ONNX: 768)"
echo "   🔤 Transformer层数: $N_LAYER (ONNX: 12)"
echo "   👀 注意力头数: $N_HEAD (ONNX: 12)"
echo "   📏 序列长度: $N_POSITIONS (ONNX: 2607)"
echo "   🎯 Plan维度: $PLAN_DIM (ONNX: 144)"
echo "   🎲 Dropout: $DROPOUT (ONNX: 0.1)"
echo ""
echo "⚖️  Loss权重:"
echo "   📝 LM权重: $LM_WEIGHT"
echo "   🎮 Plan权重: $PLAN_WEIGHT"
echo ""
echo "✨ 改进优化配置:"
echo "   Focal Loss: $USE_FOCAL_LOSS (γ=$GAMMA)"
echo "   标签平滑: $LABEL_SMOOTHING"
echo "   平衡采样: $BALANCED_SAMPLING"
echo "   💾 混合权重: ${HYBRID_WEIGHTS:-未配置}"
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
HYBRID_WEIGHTS_FLAG=""
PRETRAINED_HF_FLAG=""
PRETRAINED_FLAG=""

if [ -z "$RESUME_FLAG" ]; then
    # 只在全新训练时询问是否使用预训练
    echo "=========================================="
    echo "预训练模型配置（优先级：混合权重 > 自己的 > HuggingFace）"
    echo "=========================================="
    
    # 优先级1: 混合权重（推荐）
    if [ -n "$HYBRID_WEIGHTS" ] && [ -f "$HYBRID_WEIGHTS" ]; then
        echo "✅ 发现混合权重文件: $HYBRID_WEIGHTS"
        read -p "是否加载混合权重？ (y/n): " -n 1 -r
        echo ""
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            HYBRID_WEIGHTS_FLAG="--hybrid-weights $HYBRID_WEIGHTS"
            echo "✅ 将加载混合权重 (ONNX + HuggingFace)"
            echo "   参数覆盖率: 100% (98.23M)"
        fi
    # 优先级2: 自己的预训练
    elif [ -n "$PRETRAINED_MODEL" ] && [ -f "$PRETRAINED_MODEL" ]; then
        echo "✅ 发现自己的预训练模型: $PRETRAINED_MODEL"
        read -p "是否加载预训练GPT-2权重？ (y/n): " -n 1 -r
        echo ""
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            PRETRAINED_FLAG="--pretrained $PRETRAINED_MODEL"
            echo "✅ 将加载预训练权重（只加载GPT-2 Transformer）"
            echo "   LM Head和Plan Head将从头训练"
        fi
    # 优先级3: HuggingFace预训练
    elif [ -n "$PRETRAINED_HF" ]; then
        echo "✅ 使用HuggingFace预训练模型: $PRETRAINED_HF"
        read -p "是否加载HuggingFace预训练权重？ (y/n): " -n 1 -r
        echo ""
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            PRETRAINED_HF_FLAG="--pretrained-hf $PRETRAINED_HF"
            echo "✅ 将加载HuggingFace预训练权重"
            echo "   LM Head和Plan Head将从头训练"
        fi
    # 如果没有配置任何预训练，提示用户
    else
        echo "💡 可选：配置预训练权重"
        echo ""
        echo "   🌟 推荐方式: 混合权重 (100% 参数覆盖)"
        echo "   设置 HYBRID_WEIGHTS='/autodl-fs/data/gpt2_driver/training/checkpoints/comma_style/pytorch_hybrid_loaded.pt'"
        echo ""
        echo "   方式2: 自己的预训练模型"
        echo "   设置 PRETRAINED_MODEL='checkpoints/gpt2_distributed/pytorch_model.bin'"
        echo ""
        echo "   方式3: HuggingFace预训练模型"
        echo "   设置 PRETRAINED_HF='gpt2' 或 'gpt2-medium'"
        echo ""
        read -p "是否使用混合权重？ (y/n): " -n 1 -r
        echo ""
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            read -p "请输入混合权重文件路径: " HYBRID_WEIGHTS
            if [ -f "$HYBRID_WEIGHTS" ]; then
                HYBRID_WEIGHTS_FLAG="--hybrid-weights $HYBRID_WEIGHTS"
                echo "✅ 将加载混合权重: $HYBRID_WEIGHTS"
            else
                echo "⚠️  文件不存在，尝试其他选项"
                read -p "是否使用自己的预训练模型？ (y/n): " -n 1 -r
                echo ""
                if [[ $REPLY =~ ^[Yy]$ ]]; then
                    read -p "请输入预训练模型路径: " PRETRAINED_MODEL
                    if [ -f "$PRETRAINED_MODEL" ]; then
                        PRETRAINED_FLAG="--pretrained $PRETRAINED_MODEL"
                        echo "✅ 将加载预训练权重: $PRETRAINED_MODEL"
                    else
                        echo "⚠️  文件不存在，尝试HuggingFace"
                        read -p "请输入HuggingFace模型名称: " PRETRAINED_HF
                        PRETRAINED_HF_FLAG="--pretrained-hf $PRETRAINED_HF"
                        echo "✅ 将加载HuggingFace预训练: $PRETRAINED_HF"
                    fi
                else
                    read -p "是否使用HuggingFace预训练？ (y/n): " -n 1 -r
                    echo ""
                    if [[ $REPLY =~ ^[Yy]$ ]]; then
                        read -p "请输入模型名称 (gpt2/gpt2-medium/gpt2-large): " PRETRAINED_HF
                        PRETRAINED_HF_FLAG="--pretrained-hf $PRETRAINED_HF"
                        echo "✅ 将加载HuggingFace预训练: $PRETRAINED_HF"
                    else
                        echo "⚠️  将从头训练所有参数"
                    fi
                fi
            fi
        else
            echo "⚠️  将从头训练所有参数"
        fi
    fi
fi

echo ""
echo "=========================================="
echo "开始训练"
echo "=========================================="

# ===== 构建训练命令 =====
TRAINING_SCRIPT="train_commaai_style.py"
echo "📝 使用训练脚本: $TRAINING_SCRIPT"

if [ -n "$RESUME_FLAG" ]; then
    echo "🔄 模式: 断点续训"
else
    echo "🆕 模式: 全新训练"
fi

python3 $TRAINING_SCRIPT \
    --data-dir "$DATA_DIR" \
    --batch-size $BATCH_SIZE \
    --gradient-accumulation $GRADIENT_ACCUMULATION \
    --epochs $EPOCHS \
    --lr $LR \
    --context-len $CONTEXT_LEN \
    --vocab-size $VOCAB_SIZE \
    --lm-vocab-size $LM_VOCAB_SIZE \
    --n-embd $N_EMBD \
    --n-layer $N_LAYER \
    --n-head $N_HEAD \
    --n-positions $N_POSITIONS \
    --plan-dim $PLAN_DIM \
    --dropout $DROPOUT \
    --plan-head-type "$PLAN_HEAD_TYPE" \
    --act-horizon $ACT_HORIZON \
    --act-action-dim $ACT_ACTION_DIM \
    --act-latent-dim $ACT_LATENT_DIM \
    --act-decoder-layers $ACT_DECODER_LAYERS \
    --act-decoder-heads $ACT_DECODER_HEADS \
    --act-dropout $ACT_DROPOUT \
    --lm-weight $LM_WEIGHT \
    --plan-weight $PLAN_WEIGHT \
    --kl-weight $KL_WEIGHT \
    --pad-weight $PAD_WEIGHT \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --gamma $GAMMA \
    --label-smoothing $LABEL_SMOOTHING \
    $([ "$USE_FOCAL_LOSS" = "true" ] && echo "--use-focal-loss") \
    $([ "$BALANCED_SAMPLING" = "true" ] && echo "--balanced-sampling") \
    $RESUME_FLAG \
    $HYBRID_WEIGHTS_FLAG \
    $PRETRAINED_FLAG \
    $PRETRAINED_HF_FLAG

# ===== 训练完成 =====
echo ""
echo "=========================================="
echo "训练完成"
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
print(f"\n📐 模型配置:")
config = checkpoint.get('config', {})
print(f"   - 输入词表: {config.get('vocab_size', 'unknown')}")
print(f"   - LM词表: {config.get('lm_vocab_size', 'unknown')}")
print(f"   - 嵌入维度: {config.get('n_embd', 'unknown')}")
print(f"   - Transformer层数: {config.get('n_layer', 'unknown')}")
print(f"   - Plan维度: {config.get('plan_dim', 'unknown')} (16步×9类)")
EOF
fi

echo ""
echo "📂 Checkpoint目录: $CHECKPOINT_DIR"
echo "📊 TensorBoard日志: logs/comma_style"
echo ""
echo "💡 查看训练日志:"
echo "   tensorboard --logdir=logs/comma_style --port 6006"
echo ""
echo "💡 继续训练（增加epochs）:"
echo "   1. 修改脚本中的 EPOCHS 参数"
echo "   2. 重新运行此脚本，选择从checkpoint继续"
echo ""
echo "💡 使用模型推理:"
echo "   from models.gpt2_commaai_style import create_commaai_gpt2_model"
echo "   model = create_commaai_gpt2_model(vocab_size=1545)"
echo "   checkpoint = torch.load('$CHECKPOINT_DIR/best.pt')"
echo "   model.load_state_dict(checkpoint['model_state_dict'])"
echo ""
echo "💡 调整Loss权重:"
echo "   - 只训练Plan: LM_WEIGHT=0, PLAN_WEIGHT=1.0"
echo "   - 同时训练: LM_WEIGHT=0.5, PLAN_WEIGHT=1.0"
echo ""
echo "💡 使用混合权重训练:"
echo "   1. 生成混合权重文件 (第一次):"
echo "      cd ../canpan_model"
echo "      python3 load_hybrid_weights.py --output-path pytorch_hybrid_loaded.pt"
echo ""
echo "   2. 修改此脚本中的配置:"
echo "      HYBRID_WEIGHTS='../canpan_model/pytorch_hybrid_loaded.pt'"
echo ""
echo "   3. 重新运行此脚本:"
echo "      bash training_commaai_style.sh"
echo ""
echo "   ⭐ 提示: 混合权重包含 100% 参数 (98.23M)"
echo "   - ONNX权重: Embedding, LM Head, Plan Head"
echo "   - HuggingFace权重: Transformer线性层"
echo ""
