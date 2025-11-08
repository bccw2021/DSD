#!/usr/bin/python3
"""
将 ONNX 模型转换为 TensorRT 引擎
必须在目标设备（Jetson Thor）上运行

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃            ONNX 到 TensorRT 模型转换工具          ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

【快速开始】

  最简单的方式：
    /usr/bin/python3 training/tools/convert_to_tensorrt.py

  常见用法：
    # FP32 精度（更精确）
    /usr/bin/python3 training/tools/convert_to_tensorrt.py --fp32
    
    # 转换后测试
    /usr/bin/python3 training/tools/convert_to_tensorrt.py --test
    
    # 自定义输出
    /usr/bin/python3 training/tools/convert_to_tensorrt.py --output-dir ./engines

【参数速查】

  --fp16 / --fp32         精度选择（默认 FP16，速度快 2-3 倍）
  --workspace GB          工作空间大小（默认 4GB）
  --test                  转换完成后测试引擎
  更多参数见文档

【文档导航】

  📖 快速开始指南        文档/快速开始指南.md
  ⚡ 快速参考卡          文档/快速参考卡.txt
  📚 改进说明            文档/改进说明.md
  🔧 技术原理深度解析    文档/技术原理深度解析.md
  └─ 包含：实现原理、算法分析、代码详解、调试技巧

【常见问题】

  ❌ ImportError: 使用系统 Python (/usr/bin/python3)
  ❌ ONNX 文件不存在：先运行 examples/roam.py
  ❌ GPU 内存不足：减小工作空间 --workspace 2
  
  详见：文档/快速开始指南.md【故障排查】部分

┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
"""
import argparse
from pathlib import Path
import os
import sys

try:
  import tensorrt as trt
  import pycuda.driver as cuda
  import pycuda.autoinit
except ImportError as e:
  print("❌ 错误：TensorRT 或 PyCUDA 导入失败")
  print(f"   详细错误: {e}")
  print()
  print("🔍 可能的原因：")
  print()
  
  # 检查是否在虚拟环境中
  if os.environ.get('VIRTUAL_ENV'):
    print("⚠️  检测到虚拟环境:")
    print(f"   {os.environ['VIRTUAL_ENV']}")
    print()
    print("TensorRT 通常安装在系统 Python 中，虚拟环境可能无法访问。")
    print()
    print("解决方案 1（推荐）：使用系统 Python")
    print("  deactivate")
    print("  /usr/bin/python3 training/tools/convert_to_tensorrt.py")
    print()
    print("解决方案 2：创建系统包链接")
    print("  python examples/check_tensorrt_env.py  # 查看详细诊断")
  else:
    print("1. TensorRT 未安装或版本不兼容")
    print("   sudo apt-get install python3-libnvinfer python3-libnvinfer-dev")
    print()
    print("2. PyCUDA 未安装")
    print("   pip install pycuda")
    print()
    print("3. 运行诊断脚本查看详情:")
    print(f"   {sys.executable} examples/check_tensorrt_env.py")
  
  print()
  print("💡 或者使用 CPU 版本（无需 TensorRT）:")
  print("   python examples/roam_cpu_fallback.py <IP>")
  exit(1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 配置常量定义
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class Config:
  """转换配置常量"""
  
  # 模型配置
  MODELS = {
    'encoder': {
      'onnx_name': 'encoder.onnx',
      'trt_name': 'encoder.trt',
      'input_shape': (1, 3, 160, 256),
      'description': 'Vision Encoder - 图像处理模块'
    },
    'gpt2': {
      'onnx_name': 'gpt2.onnx',
      'trt_name': 'gpt2.trt',
      'input_shape': (1, 2607),
      'description': 'Language Model - 决策生成模块'
    }
  }
  
  # 动态输入范围配置
  DYNAMIC_SHAPE_CONFIG = {
    'input_ids': {
      'min': 1,
      'opt': 2607,      # 基于训练序列长度
      'max': 4096
    },
    'default': {
      'min': 1,
      'opt': 256,
      'max': 1024
    }
  }
  
  # 默认参数
  DEFAULT_WORKSPACE_GB = 4      # 工作空间大小（GB）
  DEFAULT_ONNX_DIR = 'examples'
  DEFAULT_OUTPUT_DIR = 'examples/tensorrt_engines'
  
  # 格式化字符串
  SEPARATOR = '=' * 60


class TensorRTConverter:
  """
  ONNX 转 TensorRT 引擎转换器
  
  功能：
    - 解析 ONNX 模型
    - 配置精度（FP16/FP32）
    - 处理动态输入
    - 构建并保存 TensorRT 引擎
    - 验证转换结果
  """
  
  def __init__(self, verbose=True):
    """
    初始化转换器
    
    Args:
      verbose: 是否输出详细日志
    """
    self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    
  def convert_onnx_to_trt(self, onnx_path: Path, engine_path: Path, 
                          fp16: bool = True, 
                          workspace_gb: int = None,
                          model_name: str = "Model"):
    """
    转换 ONNX 模型到 TensorRT 引擎
    
    详细流程：
      1. 检查输入文件存在性
      2. 创建 TensorRT builder 和 network
      3. 解析 ONNX 模型
      4. 配置精度和工作空间
      5. 处理动态输入形状
      6. 构建引擎
      7. 序列化并保存
    
    Args:
      onnx_path (Path): ONNX 模型文件路径
      engine_path (Path): 输出的 TensorRT 引擎路径
      fp16 (bool): 是否使用 FP16 精度（默认 True）
                   - True: 速度快 2-3 倍，精度略低（推荐）
                   - False: 使用 FP32，精度高，速度慢
      workspace_gb (int): TensorRT 工作空间大小（GB）
                          默认值从配置常量读取
      model_name (str): 模型名称，用于日志输出
    
    Returns:
      bool: 转换是否成功
    
    Raises:
      FileNotFoundError: 当 ONNX 文件不存在时
    """
    if workspace_gb is None:
      workspace_gb = Config.DEFAULT_WORKSPACE_GB
    
    # 输入验证
    if not onnx_path.exists():
      print(f"❌ 错误：ONNX 文件不存在: {onnx_path}")
      return False
    
    # 显示转换信息
    print(f"\n{Config.SEPARATOR}")
    print(f"📦 正在转换: {model_name}")
    print(f"📝 输入文件: {onnx_path}")
    print(f"💾 输出文件: {engine_path}")
    print(f"⚙️  精度模式: {'FP16 (快速)' if fp16 else 'FP32 (精确)'}")
    print(f"🗂️  工作空间: {workspace_gb} GB")
    print(f"{Config.SEPARATOR}\n")
    
    # 1. 创建 builder
    builder = trt.Builder(self.logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, self.logger)
    
    # 2. 解析 ONNX 模型
    print("📖 解析 ONNX 模型...")
    with open(onnx_path, 'rb') as f:
      if not parser.parse(f.read()):
        print('❌ ONNX 解析失败:')
        for i in range(parser.num_errors):
          print(f"  Error {i}: {parser.get_error(i)}")
        return False
    print("✅ ONNX 解析成功")
    
    # 3. 配置 builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    
    if fp16 and builder.platform_has_fast_fp16:
      print("✅ 启用 FP16 精度")
      config.set_flag(trt.BuilderFlag.FP16)
    elif fp16:
      print("⚠️  硬件不支持 FP16，使用 FP32")
    
    # 4. 处理动态输入 - 设置优化配置文件
    # 说明：许多 ONNX 模型包含动态维度（-1），TensorRT 需要知道：
    #   - min: 最小可接受的输入大小
    #   - opt: 优化构建时使用的尺寸（通常等于典型推理尺寸）
    #   - max: 最大可接受的输入大小
    # 这三个值定义了优化配置文件（optimization profile）
    
    has_dynamic_shape = self._check_dynamic_inputs(network)
    
    if has_dynamic_shape:
      print("🔍 检测到动态输入，设置优化配置文件...")
      profile = builder.create_optimization_profile()
      self._setup_optimization_profile(network, profile)
      config.add_optimization_profile(profile)
    
    # 5. 构建引擎
    print("🔧 构建 TensorRT 引擎（可能需要几分钟）...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
      print("❌ 引擎构建失败")
      return False
    
    # 6. 保存引擎
    print(f"💾 保存引擎到: {engine_path}")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, 'wb') as f:
      f.write(serialized_engine)
    
    # 7. 显示信息
    file_size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"✅ 转换完成！引擎大小: {file_size_mb:.2f} MB")
    
    return True
  
  def _check_dynamic_inputs(self, network) -> bool:
    """
    检查网络是否包含动态输入
    
    动态输入的维度值为 -1，表示该维度大小在推理时确定。
    
    Args:
      network: TensorRT 网络对象
    
    Returns:
      bool: 是否存在动态输入
    """
    for i in range(network.num_inputs):
      input_tensor = network.get_input(i)
      if -1 in input_tensor.shape:
        return True
    return False
  
  def _setup_optimization_profile(self, network, profile):
    """
    设置 TensorRT 优化配置文件
    
    为每个动态输入设置 min/opt/max 形状，这对 TensorRT 的
    性能优化至关重要。
    
    Args:
      network: TensorRT 网络对象
      profile: 优化配置文件对象
    """
    for i in range(network.num_inputs):
      input_tensor = network.get_input(i)
      name = input_tensor.name
      shape = input_tensor.shape
      
      min_shape = []
      opt_shape = []
      max_shape = []
      
      # 为每个维度构建 min/opt/max 值
      for dim_idx, dim in enumerate(shape):
        if dim == -1:
          # 动态维度：根据输入类型选择配置
          if 'input_ids' in name.lower():
            config = Config.DYNAMIC_SHAPE_CONFIG['input_ids']
          else:
            config = Config.DYNAMIC_SHAPE_CONFIG['default']
          
          min_shape.append(config['min'])
          opt_shape.append(config['opt'])
          max_shape.append(config['max'])
          
          print(f"  ✓ 输入 '{name}' 维度 {dim_idx} (动态)")
          print(f"    范围: min={config['min']}, opt={config['opt']}, max={config['max']}")
        else:
          # 固定维度：所有值相同
          min_shape.append(dim)
          opt_shape.append(dim)
          max_shape.append(dim)
      
      min_shape = tuple(min_shape)
      opt_shape = tuple(opt_shape)
      max_shape = tuple(max_shape)
      
      profile.set_shape(name, min_shape, opt_shape, max_shape)
      print(f"  ✓ 输入 '{name}': 原始形状={shape}")
      print(f"    └─ min={min_shape}, opt={opt_shape}, max={max_shape}")
  
  def test_engine(self, engine_path: Path, input_shape: tuple = None):
    """
    测试 TensorRT 引擎的可用性
    
    此测试执行以下操作：
      1. 加载序列化引擎
      2. 创建执行上下文
      3. 显示所有输入/输出张量的详细信息
      4. 验证数据类型和形状
    
    Args:
      engine_path (Path): .trt 引擎文件路径
      input_shape (tuple): 输入形状（可选，仅用于参考显示）
    
    Returns:
      bool: 测试是否通过
    """
    print(f"\n🧪 测试引擎: {engine_path.name}")
    
    runtime = trt.Runtime(self.logger)
    try:
      with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    except Exception as e:
      print(f"❌ 引擎加载失败: {e}")
      return False
    
    if engine is None:
      print("❌ 引擎反序列化失败")
      return False
    
    try:
      context = engine.create_execution_context()
    except Exception as e:
      print(f"❌ 执行上下文创建失败: {e}")
      return False
    
    # 显示详细的输入/输出信息
    print("\n📊 引擎信息：")
    print(f"  模型名称: {engine_path.stem}")
    print(f"  文件大小: {engine_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"  IO 张量数: {engine.num_io_tensors}")
    
    print("\n📥 输入张量：")
    input_count = 0
    for i in range(engine.num_io_tensors):
      name = engine.get_tensor_name(i)
      if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        input_count += 1
        shape = engine.get_tensor_shape(name)
        dtype = engine.get_tensor_dtype(name)
        dtype_str = self._format_dtype(dtype)
        print(f"  [{input_count}] {name:25s} shape={str(shape):20s} dtype={dtype_str}")
    
    print("\n📤 输出张量：")
    output_count = 0
    for i in range(engine.num_io_tensors):
      name = engine.get_tensor_name(i)
      if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
        output_count += 1
        shape = engine.get_tensor_shape(name)
        dtype = engine.get_tensor_dtype(name)
        dtype_str = self._format_dtype(dtype)
        print(f"  [{output_count}] {name:25s} shape={str(shape):20s} dtype={dtype_str}")
    
    print("\n✅ 引擎验证成功！")
    return True
  
  @staticmethod
  def _format_dtype(dtype) -> str:
    """将 TensorRT 数据类型转换为可读字符串"""
    dtype_map = {
      trt.float32: 'FP32',
      trt.float16: 'FP16',
      trt.int32: 'INT32',
      trt.int8: 'INT8',
      trt.bool: 'BOOL',
    }
    return dtype_map.get(dtype, str(dtype))


def main():
  """
  主函数：ONNX 到 TensorRT 转换的入口点
  
  流程：
    1. 解析命令行参数
    2. 验证输入文件存在性
    3. 创建转换器实例
    4. 转换所有模型
    5. 可选地测试生成的引擎
    6. 显示转换总结
  """
  parser = argparse.ArgumentParser(
    description="转换 ONNX 模型到 TensorRT 引擎",
    epilog="""
    示例用法：
      # 基础转换（使用 FP16）
      /usr/bin/python3 convert_to_tensorrt.py
      
      # 使用 FP32 精度
      /usr/bin/python3 convert_to_tensorrt.py --fp32
      
      # 转换后测试
      /usr/bin/python3 convert_to_tensorrt.py --test
      
      # 自定义目录
      /usr/bin/python3 convert_to_tensorrt.py --onnx-dir ./models --output-dir ./engines
    """,
    formatter_class=argparse.RawDescriptionHelpFormatter
  )
  
  parser.add_argument(
    "--onnx-dir", 
    type=str, 
    default=Config.DEFAULT_ONNX_DIR,
    help=f"ONNX 模型所在目录（默认：{Config.DEFAULT_ONNX_DIR}）"
  )
  
  parser.add_argument(
    "--output-dir", 
    type=str, 
    default=Config.DEFAULT_OUTPUT_DIR,
    help=f"输出 TensorRT 引擎目录（默认：{Config.DEFAULT_OUTPUT_DIR}）"
  )
  
  parser.add_argument(
    "--fp16", 
    action="store_true", 
    default=True,
    help="使用 FP16 精度（默认启用，速度快 2-3 倍）"
  )
  
  parser.add_argument(
    "--fp32", 
    action="store_true",
    help="使用 FP32 精度（精度更高，速度较慢，覆盖 --fp16）"
  )
  
  parser.add_argument(
    "--workspace", 
    type=int, 
    default=Config.DEFAULT_WORKSPACE_GB,
    help=f"TensorRT 工作空间大小（GB，默认：{Config.DEFAULT_WORKSPACE_GB}）"
  )
  
  parser.add_argument(
    "--test", 
    action="store_true",
    help="转换完成后测试生成的引擎（显示详细的输入/输出信息）"
  )
  
  args = parser.parse_args()
  
  # 参数处理
  onnx_dir = Path(args.onnx_dir).resolve()
  output_dir = Path(args.output_dir).resolve()
  use_fp16 = args.fp16 and not args.fp32
  
  print("\n" + "="*60)
  print("🚀 ONNX 到 TensorRT 模型转换工具")
  print("="*60)
  print(f"📁 ONNX 目录: {onnx_dir}")
  print(f"💾 输出目录: {output_dir}")
  print(f"⚙️  精度模式: {'FP16 (推荐)' if use_fp16 else 'FP32'}")
  print(f"🗂️  工作空间: {args.workspace} GB")
  print("="*60 + "\n")
  
  # 验证输入文件
  models_to_convert = []
  for model_key, model_config in Config.MODELS.items():
    onnx_path = onnx_dir / model_config['onnx_name']
    engine_path = output_dir / model_config['trt_name']
    
    if not onnx_path.exists():
      print(f"❌ 错误：找不到 {model_config['description']}")
      print(f"   期望路径: {onnx_path}")
      print(f"   请运行: examples/roam.py 下载模型")
      return
    
    models_to_convert.append({
      'name': model_key,
      'description': model_config['description'],
      'onnx_path': onnx_path,
      'engine_path': engine_path,
      'input_shape': model_config['input_shape']
    })
  
  # 创建转换器
  converter = TensorRTConverter(verbose=True)
  
  # 转换模型
  print(f"📝 准备转换 {len(models_to_convert)} 个模型...\n")
  success_count = 0
  
  for model in models_to_convert:
    success = converter.convert_onnx_to_trt(
      onnx_path=model['onnx_path'],
      engine_path=model['engine_path'],
      fp16=use_fp16,
      workspace_gb=args.workspace,
      model_name=model['description']
    )
    
    if success:
      success_count += 1
      
      # 测试引擎（如果指定了 --test）
      if args.test:
        converter.test_engine(model['engine_path'], model['input_shape'])
  
  # 显示总结
  print(f"\n{'='*60}")
  print(f"📊 转换结果总结")
  print(f"{'='*60}")
  print(f"✅ 成功: {success_count}/{len(models_to_convert)} 个模型")
  print(f"❌ 失败: {len(models_to_convert) - success_count}/{len(models_to_convert)} 个模型")
  print(f"📁 引擎位置: {output_dir}")
  print(f"{'='*60}\n")
  
  # 显示后续步骤
  if success_count == len(models_to_convert):
    print("🎉 转换成功！")
    print("\n📌 后续步骤：")
    print("  1. 验证引擎可用性：")
    print("     /usr/bin/python3 convert_to_tensorrt.py --test")
    print("\n  2. 在推理脚本中使用：")
    print("     python examples/roam_tensorrt.py <BODY_IP>")
    print("\n  3. 如需调整参数，重新转换：")
    print("     /usr/bin/python3 convert_to_tensorrt.py --fp32 --workspace 8")
  else:
    print("⚠️  转换过程中出现错误，请检查日志")
    print("   常见问题：")
    print("   - GPU 内存不足: 减小 --workspace")
    print("   - ONNX 文件损坏: 重新下载模型")


if __name__ == "__main__":
  main()

