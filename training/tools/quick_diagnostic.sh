#!/bin/bash

# 快速诊断脚本 - 检查训练环境和配置

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║                  🔍 蒸馏训练快速诊断脚本                      ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# 1. 检查数据文件
echo "📂 检查数据文件..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

TRAIN_DIR="../collected_data/train"
VAL_DIR="../collected_data/val"

if [ -d "$TRAIN_DIR" ]; then
    TRAIN_COUNT=$(ls "$TRAIN_DIR"/*.npz 2>/dev/null | wc -l)
    echo "✅ 训练数据目录: $TRAIN_DIR"
    echo "   文件数量: $TRAIN_COUNT"
else
    echo "❌ 找不到训练数据目录: $TRAIN_DIR"
fi

if [ -d "$VAL_DIR" ]; then
    VAL_COUNT=$(ls "$VAL_DIR"/*.npz 2>/dev/null | wc -l)
    echo "✅ 验证数据目录: $VAL_DIR"
    echo "   文件数量: $VAL_COUNT"
else
    echo "❌ 找不到验证数据目录: $VAL_DIR"
fi

echo ""

# 2. 检查ONNX模型
echo "🤖 检查ONNX模型..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

ONNX_PATH="../models/gpt2.onnx"
if [ -f "$ONNX_PATH" ]; then
    SIZE=$(du -h "$ONNX_PATH" | cut -f1)
    echo "✅ ONNX模型存在"
    echo "   路径: $ONNX_PATH"
    echo "   大小: $SIZE"
else
    echo "❌ 找不到ONNX模型: $ONNX_PATH"
fi

echo ""

# 3. 检查检查点
echo "💾 检查现有检查点..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

CHECKPOINT_DIRS=$(find checkpoints -maxdepth 1 -type d 2>/dev/null | sort)
if [ -z "$CHECKPOINT_DIRS" ]; then
    echo "❌ 未找到检查点目录"
else
    echo "✅ 检查点目录:"
    for dir in $CHECKPOINT_DIRS; do
        if [ "$dir" != "checkpoints" ]; then
            echo "   📁 $dir"
            LATEST=$(ls -t "$dir"/latest.pt 2>/dev/null | head -1)
            if [ -f "$LATEST" ]; then
                SIZE=$(du -h "$LATEST" | cut -f1)
                TIME=$(stat -f%Sm -t%Y-%m-%d\ %H:%M:%S "$LATEST" 2>/dev/null || stat -c%y "$LATEST" 2>/dev/null | cut -d' ' -f1-2)
                echo "      └─ latest.pt ($SIZE, $TIME)"
            fi
        fi
    done
fi

echo ""

# 4. 检查Python依赖
echo "📦 检查Python依赖..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python3 << 'PYEOF'
import sys

packages = {
    'torch': 'PyTorch',
    'onnxruntime': 'ONNX Runtime',
    'numpy': 'NumPy',
    'tensorboard': 'TensorBoard',
}

print("✅ 已安装:")
for pkg, name in packages.items():
    try:
        mod = __import__(pkg)
        version = getattr(mod, '__version__', 'unknown')
        print(f"   {name}: {version}")
    except ImportError:
        print(f"❌ 缺少: {name}")

# 检查CUDA
try:
    import torch
    if torch.cuda.is_available():
        print(f"\n✅ CUDA可用: {torch.cuda.get_device_name(0)}")
        print(f"   GPU数量: {torch.cuda.device_count()}")
    else:
        print("\n❌ CUDA不可用")
except:
    print("\n❌ 无法检查CUDA")
PYEOF

echo ""

# 5. 检查训练脚本
echo "📝 检查训练脚本..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

SCRIPT_FILES=(
    "train_with_distillation.py"
    "models/onnx_distillation.py"
    "models/gpt2_optimized_mpc.py"
    "test_onnx_output.py"
)

for file in "${SCRIPT_FILES[@]}"; do
    if [ -f "$file" ]; then
        LINES=$(wc -l < "$file")
        echo "✅ $file ($LINES 行)"
    else
        echo "❌ 找不到: $file"
    fi
done

echo ""

# 6. 检查日志目录
echo "📋 检查日志目录..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ -d "logs" ]; then
    LATEST_LOG=$(find logs -name "events.out.tfevents*" -type f 2>/dev/null | head -1)
    if [ -f "$LATEST_LOG" ]; then
        echo "✅ 日志目录存在"
        TIME=$(stat -f%Sm -t%Y-%m-%d\ %H:%M:%S "$LATEST_LOG" 2>/dev/null || stat -c%y "$LATEST_LOG" 2>/dev/null | cut -d' ' -f1-2)
        echo "   最新日志: $TIME"
    else
        echo "⚠️  日志目录存在但为空"
    fi
else
    echo "⚠️  日志目录不存在 (将在训练时创建)"
fi

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║                    ✅ 诊断完成                                 ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# 7. 建议
echo "📋 建议的下一步:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "1. 测试ONNX模型: python test_onnx_output.py"
echo "2. 恢复基线训练:"
echo "   export BATCH_SIZE=4 TEMPERATURE=5.0 EPOCHS=20"
echo "   bash training_with_distillation.sh"
echo "3. 监控训练: tensorboard --logdir logs/distilled --port 6006"
echo ""

