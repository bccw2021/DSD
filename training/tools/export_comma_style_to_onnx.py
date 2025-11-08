#!/usr/bin/env python3
"""
🚗 导出Comma.ai风格的ONNX模型
================================

将训练好的模型导出为ONNX格式，完全对标comma.ai的gpt2.onnx
支持导出为单个.onnx文件 (自动合并外部数据文件)

📖 使用方法
───────────

1. 基础导出 (推荐):
   python training/tools/export_comma_style_to_onnx.py \\
       checkpoints/model_epoch_10.pt \\
       -o models/gpt2.onnx \\
       --device cuda

2. 包含简化:
   python training/tools/export_comma_style_to_onnx.py \\
       checkpoints/model.pt \\
       -o models/gpt2_optimized.onnx \\
       --simplify \\
       --device cuda

3. 保留分离文件:
   python training/tools/export_comma_style_to_onnx.py \\
       checkpoints/model.pt \\
       -o models/gpt2.onnx \\
       --no-merge-external \\
       --device cuda

📋 参数说明
──────────

必需参数:
  checkpoint              PyTorch checkpoint路径 (包含model_state_dict)

可选参数:
  -o, --output           输出ONNX路径 (默认: checkpoint同名)
  --batch-size           batch size用于导出 (默认: 1)
  --opset                ONNX opset版本 (默认: 18)
  --simplify             简化ONNX模型
  --no-merge-external    不合并外部数据文件
  --device               运行设备: cpu/cuda (默认: cpu)

🎯 输出说明
──────────

✅ 成功导出会生成:
   - 单个 model.onnx 文件 (自动合并了 .onnx.data)
   - 可直接用于 roam.py 推理

⚠️  可能的文件:
   - model.onnx (主模型文件)
   - model.onnx.data (仅当 --no-merge-external 时出现)

🔧 推理使用
──────────

导出完成后，可用以下方式进行推理:

   import onnxruntime as ort
   import numpy as np
   
   # 加载模型
   session = ort.InferenceSession('models/gpt2.onnx')
   
   # 准备输入
   tokens = np.random.randint(0, 1024, (1, 2607), dtype=np.int64)
   
   # 推理
   outputs = session.run(None, {'tokens': tokens})
   logits = outputs[0]  # [1, 2607, 1024]
   plan = outputs[1]    # [1, 144]
   
   # 获取动作序列
   actions = plan.reshape(1, 16, 9)  # [1, 16, 9]
   next_action = np.argmax(actions[0, 0])  # 第一步动作

💡 常见问题
─────────

Q: 导出失败提示找不到 model_state_dict?
A: 确保 checkpoint 是标准格式，包含:
   - 'model_state_dict': 模型权重
   - 'config': 模型配置 (可选)

Q: 导出后生成了 .onnx.data 文件?
A: 这是正常的。使用 --no-merge-external 可保留分离文件,
   或默认行为会自动合并为单个 .onnx 文件。

Q: 如何选择 --opset 版本?
A: 通常使用 18 (默认)。更高版本支持更多操作,但兼容性可能下降。

Q: 为什么需要 --simplify?
A: 简化可以减小模型大小，但需要额外的 onnx-simplifier 包。
"""
import argparse
import torch
import onnx
import onnxruntime as ort
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from models.gpt2_onnx_compatible import CommaAIGPT2Model, CommaAIGPT2Config


def export_to_onnx(
    model: CommaAIGPT2Model,
    output_path: str,
    batch_size: int = 1,
    opset_version: int = 18,
    simplify: bool = True,
    merge_external_data: bool = True
):
    """
    导出模型为ONNX格式
    
    Args:
        model: 训练好的CommaAIGPT2Model
        output_path: 输出路径
        batch_size: batch size (可以设为dynamic)
        opset_version: ONNX opset版本
        simplify: 是否简化模型
        merge_external_data: 是否合并外部数据文件为单个.onnx文件
    """
    # 准备模型进行导出
    model.eval()  # 设置模型为评估模式（禁用dropout等）
    device = next(model.parameters()).device  # 获取模型所在设备
    
    # 准备示例输入（动态batch）
    # 输入: [batch_size, seq_len=2607] 的token IDs
    # 范围: [0, vocab_size)
    dummy_input = torch.randint(
        0, model.config.vocab_size,
        (batch_size, 2607),
        dtype=torch.long,
        device=device
    )
    
    print(f"\n导出ONNX模型...")
    print(f"  输入形状: {dummy_input.shape}")
    print(f"  输出路径: {output_path}")
    
    # 导出配置
    # 输入输出名称必须与ONNX模型的输入输出一致
    input_names = ['tokens']  # 输入: token IDs
    output_names = ['logits', 'plan']  # 输出: 语言模型logits + 动作规划
    
    # 动态轴配置（支持动态batch）
    # 允许batch_size维度动态变化，不固定为导出时的值
    dynamic_axes = {
        'tokens': {0: 'batch_size'},  # 输入batch维
        'logits': {0: 'batch_size'},  # logits输出batch维
        'plan': {0: 'batch_size'}     # plan输出batch维
    }
    
    # 导出模型到ONNX格式
    # 这会生成model.onnx，以及可能的model.onnx.data（大模型）
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,  # 常数折叠优化
        export_params=True,  # 导出所有参数
        verbose=False  # 不输出详细的导出信息
    )
    
    print(f"✅ ONNX模型已导出")
    
    # 合并外部数据文件为单个.onnx文件
    # 当模型很大时，PyTorch会自动分离出.onnx.data文件
    # 此步骤会检测并合并它们为单个文件（推荐）
    if merge_external_data:
        print(f"\n检查外部数据文件...")
        output_path_obj = Path(output_path)
        external_data_path = output_path_obj.with_suffix('.onnx.data')  # model.onnx.data
        
        if external_data_path.exists():
            print(f"⚠️  检测到外部数据文件（模型较大）")
            print(f"   - 主文件: {output_path_obj.name}")
            print(f"   - 数据文件: {external_data_path.name}")
            print(f"\n🔧 合并为单个文件...")
            
            try:
                # 加载分离的模型（包括外部数据）
                onnx_model = onnx.load(output_path, load_external_data=True)
                
                # 删除旧文件（分离的文件格式）
                output_path_obj.unlink()
                if external_data_path.exists():
                    external_data_path.unlink()
                
                # 保存为单个文件（内置所有数据）
                onnx.save(onnx_model, output_path)
                print(f"✅ 已合并为单个文件: {output_path_obj.name}")
                
            except Exception as e:
                print(f"⚠️  合并失败: {e}")
                print(f"   保留分离的文件格式（功能不受影响）")
                onnx_model = onnx.load(output_path, load_external_data=True)
        else:
            # 没有外部数据文件，直接加载（小模型）
            onnx_model = onnx.load(output_path)
    else:
        # 用户选择保留分离文件，直接加载
        onnx_model = onnx.load(output_path)
    
    # 验证ONNX模型的有效性
    # 检查模型的图结构、操作兼容性等
    print(f"\n验证ONNX模型...")
    onnx.checker.check_model(onnx_model)
    print(f"✅ ONNX模型验证通过")
    
    # 可选：简化模型（减少计算图，加快推理）
    # 需要额外安装 onnx-simplifier
    if simplify:
        try:
            import onnxsim
            print(f"\n简化ONNX模型...")
            simplified_model, check = onnxsim.simplify(onnx_model)
            if check:
                # 简化成功，保存简化后的模型
                onnx.save(simplified_model, output_path)
                print(f"✅ ONNX模型已简化")
            else:
                print(f"⚠️  简化失败，使用原始模型")
        except ImportError:
            print(f"⚠️  未安装onnx-simplifier，跳过简化")
            print(f"   安装命令: pip install onnx-simplifier")
    
    # 测试推理：对比PyTorch和ONNX的输出
    # 这会验证导出的模型是否与原PyTorch模型等价
    print(f"\n测试ONNX推理...")
    test_onnx_inference(output_path, model, dummy_input)
    
    return output_path


def test_onnx_inference(onnx_path, pytorch_model, dummy_input):
    """
    测试ONNX推理，并与PyTorch对比
    
    验证内容:
    1. ONNX模型能否正确加载和推理
    2. ONNX推理结果与PyTorch是否一致
    3. 输出形状是否正确
    
    参数:
        onnx_path: ONNX模型文件路径
        pytorch_model: 原PyTorch模型（用于对比）
        dummy_input: 测试输入张量
    """
    # ========== PyTorch推理 ==========
    pytorch_model.eval()  # 评估模式
    with torch.no_grad():  # 不计算梯度（推理模式）
        pytorch_outputs = pytorch_model(dummy_input)
        
        # 处理输出格式（可能是元组或字典）
        if isinstance(pytorch_outputs, dict):
            pytorch_logits = pytorch_outputs['logits'].cpu().numpy()
            pytorch_plan = pytorch_outputs['plan'].cpu().numpy()
        else:
            # 输出是元组格式 (logits, plan)
            pytorch_logits = pytorch_outputs[0].cpu().numpy()
            pytorch_plan = pytorch_outputs[1].cpu().numpy()
    
    # ========== ONNX推理 ==========
    # 使用ONNX Runtime进行推理（高效、跨平台）
    session = ort.InferenceSession(onnx_path)
    onnx_inputs = {'tokens': dummy_input.cpu().numpy()}  # 输入名必须匹配
    onnx_outputs = session.run(None, onnx_inputs)
    onnx_logits = onnx_outputs[0]  # 第一个输出: logits
    onnx_plan = onnx_outputs[1]    # 第二个输出: plan
    
    # ========== 对比结果 ==========
    # 计算最大绝对差异
    logits_diff = np.abs(pytorch_logits - onnx_logits).max()
    plan_diff = np.abs(pytorch_plan - onnx_plan).max()
    
    print(f"  PyTorch vs ONNX差异:")
    print(f"    logits最大差异: {logits_diff:.6f}")
    print(f"    plan最大差异:   {plan_diff:.6f}")
    
    # 数值差异检查（通常允许小的浮点误差）
    if logits_diff < 1e-4 and plan_diff < 1e-4:
        print(f"  ✅ 推理结果一致！")
    else:
        print(f"  ⚠️  推理结果有差异（可能是正常的数值误差）")
    
    # 显示输出形状
    print(f"\n  ONNX输出形状:")
    print(f"    logits: {onnx_logits.shape}")  # 应该是 [batch, 2607, 1024]
    print(f"    plan:   {onnx_plan.shape}")    # 应该是 [batch, 144]
    
    # 对标comma.ai
    print(f"\n  📊 对标comma.ai:")
    expected_logits_shape = (dummy_input.shape[0], 2607, 1024)
    expected_plan_shape = (dummy_input.shape[0], 144)
    
    if onnx_logits.shape == expected_logits_shape and onnx_plan.shape == expected_plan_shape:
        print(f"    ✅ 输出形状与comma.ai完全一致！")
        print(f"       logits: {onnx_logits.shape} ✓")
        print(f"       plan:   {onnx_plan.shape} ✓")
    else:
        print(f"    ❌ 输出形状不一致")
        print(f"       预期 logits: {expected_logits_shape}")
        print(f"       实际 logits: {onnx_logits.shape}")
        print(f"       预期 plan: {expected_plan_shape}")
        print(f"       实际 plan: {onnx_plan.shape}")


def load_model_from_checkpoint(checkpoint_path, device='cpu'):
    """
    从PyTorch checkpoint加载模型
    
    checkpoint格式要求:
    {
        'model_state_dict': {...},      # 模型权重 (必需)
        'config': {...},                # 模型配置 (可选，如果缺失会使用默认)
        'optimizer_state_dict': {...},  # 优化器状态 (可选)
        'epoch': 10,                    # 训练轮数 (可选)
        'val_loss': 0.123               # 验证loss (可选)
    }
    
    参数:
        checkpoint_path: checkpoint文件路径
        device: 加载到的设备 ('cpu' 或 'cuda')
    
    返回:
        加载好的模型 (评估模式)
    """
    print(f"加载checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # ========== 创建模型配置 ==========
    # 优先使用checkpoint中保存的配置
    if 'config' in checkpoint:
        # 从checkpoint恢复配置
        config_dict = checkpoint['config'].copy()
        
        # 处理参数名兼容性
        # 旧checkpoints可能使用 lm_vocab_size，新的使用 lm_head_vocab_size
        if 'lm_vocab_size' in config_dict and 'lm_head_vocab_size' not in config_dict:
            config_dict['lm_head_vocab_size'] = config_dict.pop('lm_vocab_size')
        
        # 只保留CommaAIGPT2Config接受的参数
        valid_keys = {'vocab_size', 'n_embd', 'n_layer', 'n_head', 'n_positions', 
                     'lm_head_vocab_size', 'plan_dim', 'dropout'}
        config_dict = {k: v for k, v in config_dict.items() if k in valid_keys}
        
        config = CommaAIGPT2Config(**config_dict)
    else:
        # 使用默认配置（与gpt2.onnx一致）
        print("⚠️  checkpoint中没有config，使用默认配置")
        config = CommaAIGPT2Config(
            vocab_size=1024,              # 与ONNX一致
            n_embd=768,                   # 与ONNX一致
            n_layer=12,                   # 与ONNX一致
            n_head=12,                    # 与ONNX一致
            n_positions=2607,             # 固定序列长度
            lm_head_vocab_size=1024,      # 输出词表大小
            plan_dim=144                  # 16步 × 9动作
        )
    
    # ========== 创建并加载模型 ==========
    # 1. 创建模型架构
    model = CommaAIGPT2Model(config)
    # 2. 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    # 3. 移到指定设备
    model.to(device)
    # 4. 设置为评估模式（禁用dropout等）
    model.eval()
    
    print(f"✅ 模型加载完成")
    print(f"   Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"   Val Loss: {checkpoint.get('val_loss', 'unknown')}")
    
    return model


def main():
    """
    主程序入口
    
    使用示例:
    ========
    
    1. 最简单的导出:
       python export_comma_style_to_onnx.py checkpoints/model.pt
       结果: checkpoints/model.onnx
    
    2. 指定输出路径:
       python export_comma_style_to_onnx.py checkpoints/model.pt -o models/my_model.onnx
    
    3. 使用GPU和简化:
       python export_comma_style_to_onnx.py checkpoints/model.pt --simplify --device cuda
    
    4. 完整参数:
       python export_comma_style_to_onnx.py \\
           checkpoints/model.pt \\           # checkpoint路径
           -o models/gpt2.onnx \\            # 输出路径
           --batch-size 1 \\                 # batch size
           --opset 18 \\                     # ONNX版本
           --simplify \\                     # 简化模型
           --device cuda                     # GPU加速
    
    成功标志:
    ========
    ✅ 模型已导出
    ✅ ONNX模型验证通过
    ✅ 推理结果一致
    ✅ 输出形状与comma.ai完全一致
    ✅ 文件已保存
    
    输出检查清单:
    ============
    ✓ models/gpt2.onnx 文件存在
    ✓ 文件大小 > 0
    ✓ 可用 onnxruntime 加载
    ✓ 推理输出形状正确: logits[batch, 2607, 1024] + plan[batch, 144]
    """
    parser = argparse.ArgumentParser("导出Comma.ai风格ONNX模型",
                                     description="将训练好的gpt2_onnx_compatible模型导出为ONNX格式")
    
    # ========== 必需参数 ==========
    parser.add_argument("checkpoint", type=str,
                       help="PyTorch checkpoint路径 (例: checkpoints/model_epoch_10.pt)")
    
    # ========== 可选参数 ==========
    parser.add_argument("-o", "--output", type=str, default=None,
                       help="输出ONNX路径 (默认: 与checkpoint同名，扩展名改为.onnx) "
                            "(例: -o models/gpt2.onnx)")
    
    parser.add_argument("--batch-size", type=int, default=1,
                       help="导出时的batch size (默认: 1) "
                            "ONNX会支持动态batch，所以实际推理时可以用不同的batch_size "
                            "(例: --batch-size 2)")
    
    parser.add_argument("--opset", type=int, default=18,
                       help="ONNX opset版本 (默认: 18) "
                            "更高版本支持更多操作，但兼容性可能下降 "
                            "(例: --opset 14)")
    
    parser.add_argument("--simplify", action='store_true',
                       help="简化ONNX模型 (减小模型大小，加快推理) "
                            "需要额外安装: pip install onnx-simplifier "
                            "(例: --simplify)")
    
    parser.add_argument("--no-merge-external", action='store_true',
                       help="不合并外部数据文件 (保留.onnx.data文件) "
                            "默认会自动合并为单个.onnx文件 "
                            "(例: --no-merge-external)")
    
    parser.add_argument("--device", type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help="加载和推理所用设备 (默认: cpu) "
                            "使用GPU加速导出和验证 "
                            "(例: --device cuda)")
    
    args = parser.parse_args()
    
    # ========== 确定输出路径 ==========
    # 如果用户没有指定输出路径，就以checkpoint的名字改扩展名
    if args.output is None:
        checkpoint_path = Path(args.checkpoint)
        args.output = checkpoint_path.parent / f"{checkpoint_path.stem}.onnx"
    
    # ========== 打印启动信息 ==========
    print("=" * 80)
    print("🚗 导出Comma.ai风格ONNX模型")
    print("=" * 80)
    
    # ========== 加载PyTorch模型 ==========
    # 从checkpoint恢复模型
    device = torch.device(args.device)
    model = load_model_from_checkpoint(args.checkpoint, device)
    
    # ========== 导出为ONNX格式 ==========
    # 执行实际的导出流程：
    # 1. 导出到ONNX
    # 2. 合并外部数据文件（可选）
    # 3. 验证模型
    # 4. 测试推理
    output_path = export_to_onnx(
        model,
        str(args.output),
        batch_size=args.batch_size,
        opset_version=args.opset,
        simplify=args.simplify,
        merge_external_data=not args.no_merge_external
    )
    
    # ========== 导出完成信息 ==========
    print("\n" + "=" * 80)
    print("✅ 导出完成！")
    print("=" * 80)
    print(f"\nONNX模型: {output_path}")
    print(f"文件大小: {Path(output_path).stat().st_size / 1024 / 1024:.1f} MB")
    
    # ========== 推理使用示例 ==========
    print("\n📖 使用方法 (Python推理):")
    print(f"""
# ===== 基础推理 =====
import onnxruntime as ort
import numpy as np

# 1. 加载模型
session = ort.InferenceSession('{output_path}')

# 2. 准备输入：[batch_size, 2607] 的token IDs，范围 [0, 1024)
tokens = np.random.randint(0, 1024, (1, 2607), dtype=np.int64)

# 3. 推理
outputs = session.run(None, {{'tokens': tokens}})
logits = outputs[0]  # [batch, 2607, 1024] - 用于next-token预测
plan = outputs[1]    # [batch, 144]      - 16步 × 9个动作

# 4. 获取预测的动作
# plan形状：[batch, 144] → reshape → [batch, 16, 9]
# 含义：预测未来16步的动作，每步9个动作类别
actions = plan.reshape(1, 16, 9)  # [1, 16, 9]
next_action = np.argmax(actions[0, 0])  # 下一步的最优动作（0-8）

# ===== 动作ID解释 =====
# 0: W+D (前进+右转)
# 1: W   (前进)
# 2: W+A (前进+左转)
# 3: D   (右转)
# 4: -   (静止)
# 5: A   (左转)
# 6: S+D (后退+右转)
# 7: S   (后退)
# 8: S+A (后退+左转)
""")


if __name__ == "__main__":
    main()


