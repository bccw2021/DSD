#!/bin/bash

# ============================================================================
# 蒸馏训练自动化脚本 (支持分布式训练)
# 参考: training_commaai_style.sh
#
# 功能:
# - 自动检测GPU数量并启用分布式训练
# - 支持渐进式蒸馏
# - 自动管理检查点
# - 详细的参数配置
#
# 作者: AI Assistant
# 日期: 2025-11-08
# ============================================================================

set -e

# ============================================================================
# 配置参数
# ============================================================================

# 数据配置
DATA_DIR="${DATA_DIR:-../collected_data}"
CONTEXT_LEN=2607

# 蒸馏参数
TEACHER_ONNX_PATH="${TEACHER_ONNX_PATH:-../models/gpt2.onnx}"
MODEL_MODE="${MODEL_MODE:-balanced}"  # efficient/accurate/balanced
TEMPERATURE="${TEMPERATURE:-4.0}"
ALPHA="${ALPHA:-0.7}"
PROGRESSIVE="${PROGRESSIVE:-true}"    # 启用渐进式蒸馏

# 训练参数
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-1e-4}"

# 检查点配置
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/distilled}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-10}"
VAL_INTERVAL="${VAL_INTERVAL:-5}"
RESUME="${RESUME:-}"                  # 用于恢复训练

# ============================================================================
# 打印配置
# ============================================================================

print_config() {
    echo ""
    echo "╔════════════════════════════════════════════════════════════════════╗"
    echo "║              蒸馏训练自动化脚本 - 分布式支持                     ║"
    echo "╚════════════════════════════════════════════════════════════════════╝"
    echo ""
    echo "📊 数据配置:"
    echo "  - 数据目录: $DATA_DIR"
    echo "  - 上下文长度: $CONTEXT_LEN"
    echo ""
    echo "🎓 蒸馏配置:"
    echo "  - ONNX教师模型: $TEACHER_ONNX_PATH"
    echo "  - 学生模型模式: $MODEL_MODE"
    echo "  - 蒸馏温度: $TEMPERATURE"
    echo "  - KL损失权重: $ALPHA"
    echo "  - 渐进式蒸馏: $PROGRESSIVE"
    echo ""
    echo "🚀 训练参数:"
    echo "  - Epochs: $EPOCHS"
    echo "  - 每GPU Batch Size: $BATCH_SIZE"
    echo "  - 学习率: $LR"
    echo ""
    echo "💾 检查点配置:"
    echo "  - 保存目录: $CHECKPOINT_DIR"
    echo "  - 保存间隔: $CHECKPOINT_INTERVAL epochs"
    echo "  - 验证间隔: $VAL_INTERVAL epochs"
    if [ ! -z "$RESUME" ]; then
        echo "  - 恢复路径: $RESUME"
    fi
    echo ""
}

# ============================================================================
# GPU检查
# ============================================================================

check_gpu() {
    echo "🔍 GPU检查..."
    
    if ! command -v nvidia-smi &> /dev/null; then
        echo "❌ nvidia-smi 未找到，请确保NVIDIA GPU驱动已安装"
        exit 1
    fi
    
    GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
    
    if [ $GPU_COUNT -eq 0 ]; then
        echo "❌ 未检测到GPU"
        exit 1
    fi
    
    echo "✅ 检测到 $GPU_COUNT 张GPU"
    echo ""
    
    # 显示GPU信息
    echo "📋 GPU信息:"
    nvidia-smi --list-gpus
    echo ""
}

# ============================================================================
# 构建训练命令
# ============================================================================

build_command() {
    local cmd="python train_with_distillation.py"
    
    # 基础参数
    cmd="$cmd --data-dir $DATA_DIR"
    cmd="$cmd --teacher-onnx-path $TEACHER_ONNX_PATH"
    cmd="$cmd --model-mode $MODEL_MODE"
    
    # 蒸馏参数
    cmd="$cmd --temperature $TEMPERATURE"
    cmd="$cmd --alpha $ALPHA"
    
    if [ "$PROGRESSIVE" == "true" ]; then
        cmd="$cmd --progressive"
    fi
    
    # 训练参数
    cmd="$cmd --epochs $EPOCHS"
    cmd="$cmd --batch-size $BATCH_SIZE"
    cmd="$cmd --lr $LR"
    cmd="$cmd --context-len $CONTEXT_LEN"
    
    # 检查点参数
    cmd="$cmd --checkpoint-dir $CHECKPOINT_DIR"
    cmd="$cmd --checkpoint-interval $CHECKPOINT_INTERVAL"
    cmd="$cmd --val-interval $VAL_INTERVAL"
    
    if [ ! -z "$RESUME" ]; then
        cmd="$cmd --resume $RESUME"
    fi
    
    echo "$cmd"
}

# ============================================================================
# 主程序
# ============================================================================

main() {
    echo ""
    echo "╔════════════════════════════════════════════════════════════════════╗"
    echo "║                                                                    ║"
    echo "║                  🎓 蒸馏训练 - 分布式训练脚本                      ║"
    echo "║                                                                    ║"
    echo "╚════════════════════════════════════════════════════════════════════╝"
    echo ""
    
    # 打印配置
    print_config
    
    # GPU检查
    check_gpu
    
    # 数据检查
    echo "📂 数据检查..."
    if [ ! -d "$DATA_DIR" ]; then
        echo "❌ 数据目录不存在: $DATA_DIR"
        exit 1
    fi
    echo "✅ 数据目录有效"
    echo ""
    
    # ONNX模型检查
    echo "🔍 ONNX模型检查..."
    if [ ! -f "$TEACHER_ONNX_PATH" ]; then
        echo "⚠️  警告: ONNX模型不存在 $TEACHER_ONNX_PATH"
        echo "   训练可能会失败，请确保模型路径正确"
        echo ""
    else
        echo "✅ ONNX模型存在"
        echo ""
    fi
    
    # 创建检查点目录
    echo "📁 创建目录..."
    mkdir -p "$CHECKPOINT_DIR"
    mkdir -p logs/distilled
    echo "✅ 目录已创建"
    echo ""
    
    # 构建训练命令
    echo "🔨 构建训练命令..."
    TRAIN_CMD=$(build_command)
    echo ""
    echo "📝 执行命令:"
    echo "$TRAIN_CMD"
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    # 显示预期运行参数
    echo "📊 预期运行参数:"
    echo "  - 模式: 自动分布式训练 ($GPU_COUNT GPUs)"
    echo "  - 学生模型: $MODEL_MODE 模式"
    echo "  - 蒸馏方式: $([ "$PROGRESSIVE" == "true" ] && echo "渐进式蒸馏" || echo "固定参数蒸馏")"
    echo "  - 有效Batch Size: $(($BATCH_SIZE * $GPU_COUNT))"
    echo "  - 预期内存: 约 $(($BATCH_SIZE * 4 / 1024)) GB/GPU"
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    # 执行训练
    echo "🚀 开始训练..."
    echo ""
    
    eval "$TRAIN_CMD"
    
    TRAIN_EXIT_CODE=$?
    
    if [ $TRAIN_EXIT_CODE -eq 0 ]; then
        echo ""
        echo "╔════════════════════════════════════════════════════════════════════╗"
        echo "║                                                                    ║"
        echo "║                   ✅ 训练完成！                                     ║"
        echo "║                                                                    ║"
        echo "╚════════════════════════════════════════════════════════════════════╝"
        echo ""
        echo "📁 检查点已保存到: $CHECKPOINT_DIR"
        echo "📊 日志已保存到: logs/distilled"
        echo ""
        echo "📈 TensorBoard 查看命令:"
        echo "   tensorboard --logdir logs/distilled --port 6006"
        echo ""
        echo "🎓 模型使用:"
        echo "   - 最佳模型: $CHECKPOINT_DIR/best.pt"
        echo "   - 最终模型: $CHECKPOINT_DIR/final.pt"
        echo ""
    else
        echo ""
        echo "❌ 训练失败，退出代码: $TRAIN_EXIT_CODE"
        exit $TRAIN_EXIT_CODE
    fi
}

# ============================================================================
# 执行主程序
# ============================================================================

main "$@"

