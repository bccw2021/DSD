#!/usr/bin/env python3
"""
测试ONNX模型输出的诊断脚本
验证ONNX模型是否能正确加载和推理
"""

import sys
import numpy as np
from pathlib import Path

# 检查模型文件
ONNX_PATH = Path("../models/gpt2.onnx")
if not ONNX_PATH.exists():
    print(f"❌ ONNX模型不存在: {ONNX_PATH.absolute()}")
    sys.exit(1)

print(f"✅ 找到ONNX模型: {ONNX_PATH.absolute()}")

# 尝试导入onnxruntime
try:
    import onnxruntime as ort
    print("✅ onnxruntime已导入")
except ImportError:
    print("❌ 缺少onnxruntime，请运行: pip install onnxruntime")
    sys.exit(1)

print("\n" + "="*70)
print("🔍 加载ONNX模型...")
print("="*70)

try:
    sess = ort.InferenceSession(str(ONNX_PATH))
    print("✅ ONNX模型加载成功")
except Exception as e:
    print(f"❌ 加载失败: {e}")
    sys.exit(1)

# 检查输入和输出
print("\n📋 模型信息:")
print(f"   输入数量: {len(sess.get_inputs())}")
for i, inp in enumerate(sess.get_inputs()):
    print(f"   输入{i}: 名称='{inp.name}', 形状={inp.shape}, 类型={inp.type}")

print(f"   输出数量: {len(sess.get_outputs())}")
for i, out in enumerate(sess.get_outputs()):
    print(f"   输出{i}: 名称='{out.name}', 形状={out.shape}, 类型={out.type}")

# 测试推理
print("\n" + "="*70)
print("🧪 运行推理测试...")
print("="*70)

batch_size = 2
seq_len = 2607
vocab_size = 1024

print(f"\n输入配置:")
print(f"  Batch Size: {batch_size}")
print(f"  序列长度: {seq_len}")
print(f"  词汇表大小: {vocab_size}")

# 创建假输入
input_ids = np.random.randint(0, vocab_size, (batch_size, seq_len), dtype=np.int64)
print(f"\n生成假输入:")
print(f"  形状: {input_ids.shape}")
print(f"  数据范围: [{input_ids.min()}, {input_ids.max()}]")

# 运行推理
try:
    print("\n执行ONNX推理...")
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: input_ids})
    print(f"✅ 推理成功，得到{len(outputs)}个输出")
except Exception as e:
    print(f"❌ 推理失败: {e}")
    sys.exit(1)

# 分析输出
print("\n" + "="*70)
print("📊 输出分析:")
print("="*70)

for i, output in enumerate(outputs):
    print(f"\n输出{i}:")
    print(f"  形状: {output.shape}")
    print(f"  数据类型: {output.dtype}")
    print(f"  数据范围: [{output.min():.4f}, {output.max():.4f}]")
    print(f"  平均值: {output.mean():.4f}")
    print(f"  标准差: {output.std():.4f}")
    
    # 特殊检查
    if output.size == 0:
        print(f"  ⚠️ 警告: 输出为空!")
    if np.isnan(output).any():
        print(f"  ⚠️ 警告: 输出包含NaN!")
    if np.isinf(output).any():
        print(f"  ⚠️ 警告: 输出包含Inf!")

# 验证输出维度
print("\n" + "="*70)
print("✅ 预期验证:")
print("="*70)

# 假设输出0是logits (batch, seq_len, vocab_size)
# 假设输出1是plan (batch, 144) 或 (batch, 16, 9)

if len(outputs) >= 2:
    logits = outputs[0]
    plan = outputs[1]
    
    print(f"\nLogits输出:")
    print(f"  期望形状: ({batch_size}, {seq_len}, {vocab_size})")
    print(f"  实际形状: {logits.shape}")
    if logits.shape == (batch_size, seq_len, vocab_size):
        print("  ✅ 形状匹配")
    else:
        print(f"  ❌ 形状不匹配!")
    
    print(f"\nPlan输出:")
    print(f"  可能形状1: ({batch_size}, 144)")
    print(f"  可能形状2: ({batch_size}, 16, 9)")
    print(f"  实际形状: {plan.shape}")
    if plan.shape == (batch_size, 144) or plan.shape == (batch_size, 16, 9):
        print("  ✅ 形状可接受")
    else:
        print(f"  ⚠️ 形状可能不符预期")

print("\n" + "="*70)
print("✅ ONNX模型诊断完成")
print("="*70)

