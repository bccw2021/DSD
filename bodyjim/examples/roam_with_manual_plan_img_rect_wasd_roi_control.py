#!/usr/bin/python3
"""
混合控制模式：手动 WASD 控制 + TensorRT GPT-2 自动驾驶
- 手动控制（WASD）优先级高于自动驾驶
- 当按下 WASD 任意键时，使用手动控制
- 没有按键时，自动切换到 GPT-2 自动驾驶
- 按 ESC 或关闭窗口退出

这组参数都在控制“规则动作”对最终动作的影响力度与接管条件：

- `--rule-weight-base 0.05`  
  规则权重的起始值。即使风险接近 0，也会给规则一个 5% 的基础影响力，用来做轻微修正。

- `--rule-weight-gain 0.4`  
  风险（遮挡率等）与规则权重的增益系数。风险越高，权重越大，增量约为 `风险 × 0.4`。

- `--rule-weight-max 0.4`  
  规则权重的上限。即便风险极高，规则最多只占 40% 比重，其余仍由 GPT 输出决定。

- `--rule-weight-smooth 0.4`  
  权重平滑系数（0-1）。值越大越依赖上一帧的权重，减缓权重跳变，避免指令抖动。

- `--rule-override-threshold 0.6`  
  风险超过 0.6 时，直接由规则接管（权重设为 1），例如近距离障碍或严重遮挡。低于此阈值时以权重融合。


必须先运行 convert_to_tensorrt.py 转换模型
注意：此脚本使用 /usr/bin/python3 (系统 Python)，因为 TensorRT 通常只在系统 Python 中可用
"""
import argparse
from pathlib import Path
from dataclasses import dataclass
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import pygame

import sys
import os

try:
  import tensorrt as trt
  import pycuda.driver as cuda
  import pycuda.autoinit
except ImportError as e:
  print("❌ 错误：TensorRT 或 PyCUDA 导入失败")
  print(f"   详细错误: {e}")
  print()
  
  if os.environ.get('VIRTUAL_ENV'):
    print("⚠️  检测到虚拟环境，TensorRT 可能无法访问")
    print()
    print("解决方案：使用系统 Python")
    print("  deactivate")
    print("  /usr/bin/python3 examples/roam_with_manual_control.py <IP>")
  else:
    print("安装步骤：")
    print("  1. TensorRT: sudo apt-get install python3-libnvinfer python3-libnvinfer-dev")
    print("  2. PyCUDA: pip install pycuda")
    print()
    print("诊断: python examples/check_tensorrt_env.py")
  
  print()
  print("💡 或者使用 CPU 版本（无需 TensorRT）:")
  print("   python examples/roam_cpu_fallback.py <IP>")
  exit(1)

from bodyjim import BodyEnv
from bodyjim.wrappers import SkipFrame, LagTracker


class ImageSaver:
  """原始图像保存器"""
  
  def __init__(self, output_dir: str = None, save_preprocessed: bool = False):
    """
    Args:
      output_dir: 输出目录
      save_preprocessed: 是否同时保存预处理后的图像（encoder.trt的输入）
    """
    self.output_dir = Path(output_dir) if output_dir else None
    self.frame_count = 0
    self.enabled = output_dir is not None
    self.save_preprocessed = save_preprocessed
    
    if self.enabled:
      # 创建带时间戳的子目录
      timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
      self.save_dir = self.output_dir / f"session_{timestamp}"
      self.save_dir.mkdir(parents=True, exist_ok=True)
      
      # 如果需要保存预处理图像，创建子目录
      if self.save_preprocessed:
        self.raw_dir = self.save_dir / "raw"  # 原始图像
        self.preprocessed_dir = self.save_dir / "preprocessed"  # 预处理后
        self.raw_dir.mkdir(exist_ok=True)
        self.preprocessed_dir.mkdir(exist_ok=True)
        print(f"📁 图像保存目录: {self.save_dir}")
        print(f"  - 原始图像: {self.raw_dir}")
        print(f"  - 预处理图像: {self.preprocessed_dir}")
      else:
        print(f"📁 图像保存目录: {self.save_dir}")
  
  def save_frame(self, img: np.ndarray, mode: str = "auto", preprocessed_img: np.ndarray = None, wasd_keys: list[str] = None):
    """保存一帧图像
    
    Args:
      img: 原始图像（BGR格式，来自环境）
      mode: 控制模式标签 ("auto", "manual", "stopped")
      preprocessed_img: 预处理后的图像（encoder.trt的输入，可选）
      wasd_keys: 当前按下的WASD按键列表（例如 ['w', 'a']）
    """
    if not self.enabled:
      return
    
    # 构建文件名，包含WASD按键信息
    if wasd_keys and len(wasd_keys) > 0:
      keys_str = "_".join(wasd_keys)
      filename = f"frame_{self.frame_count:06d}_{mode}_{keys_str}.jpg"
    else:
      filename = f"frame_{self.frame_count:06d}_{mode}.jpg"
    
    if self.save_preprocessed and preprocessed_img is not None:
      # 保存原始图像到 raw/ 目录
      raw_filepath = self.raw_dir / filename
      cv2.imwrite(str(raw_filepath), img)
      
      # 保存预处理图像到 preprocessed/ 目录
      # preprocessed_img 格式: (1, 3, 160, 256) float32 NCHW
      # 转换回 HWC uint8 以便保存为图像
      prep_img = preprocessed_img[0].transpose(1, 2, 0).astype(np.uint8)  # (160, 256, 3)
      prep_filepath = self.preprocessed_dir / filename
      cv2.imwrite(str(prep_filepath), prep_img)
    else:
      # 只保存原始图像
      filepath = self.save_dir / filename
      cv2.imwrite(str(filepath), img)
    
    self.frame_count += 1
  
  def get_stats(self) -> dict:
    """获取保存统计信息"""
    if not self.enabled:
      return {"enabled": False}
    
    return {
      "enabled": True,
      "total_frames": self.frame_count,
      "save_dir": str(self.save_dir)
    }


class PerformanceTracker:
  """性能追踪器 - 测量推理时间并计算统计信息"""
  
  def __init__(self, window_size: int = 100):
    self.window_size = window_size
    self.inference_times = deque(maxlen=window_size)
    self.tokenizer_times = deque(maxlen=window_size)
    self.gpt_times = deque(maxlen=window_size)
    self.total_inferences = 0
  
  def record(self, total_time: float, tokenizer_time: float = 0.0, gpt_time: float = 0.0):
    """记录一次推理的时间"""
    self.inference_times.append(total_time)
    self.tokenizer_times.append(tokenizer_time)
    self.gpt_times.append(gpt_time)
    self.total_inferences += 1
  
  def get_stats(self) -> dict:
    """获取性能统计信息"""
    if not self.inference_times:
      return {}
    
    times = list(self.inference_times)
    return {
      'avg_ms': np.mean(times) * 1000,
      'min_ms': np.min(times) * 1000,
      'max_ms': np.max(times) * 1000,
      'fps': 1.0 / np.mean(times) if np.mean(times) > 0 else 0,
      'total_count': self.total_inferences,
      'tokenizer_avg_ms': np.mean(self.tokenizer_times) * 1000 if self.tokenizer_times else 0,
      'gpt_avg_ms': np.mean(self.gpt_times) * 1000 if self.gpt_times else 0,
    }
  
  def print_stats(self):
    """打印性能统计"""
    stats = self.get_stats()
    if stats:
      print(f"\n{'='*60}")
      print(f"⏱️  推理性能统计 (最近 {len(self.inference_times)} 次)")
      print(f"{'='*60}")
      print(f"总推理次数: {stats['total_count']}")
      print(f"平均延迟: {stats['avg_ms']:.2f} ms")
      print(f"最小延迟: {stats['min_ms']:.2f} ms")
      print(f"最大延迟: {stats['max_ms']:.2f} ms")
      print(f"推理 FPS: {stats['fps']:.2f}")
      if stats['tokenizer_avg_ms'] > 0:
        print(f"\n分项时间:")
        print(f"  Tokenizer: {stats['tokenizer_avg_ms']:.2f} ms")
        print(f"  GPT: {stats['gpt_avg_ms']:.2f} ms")
      print(f"{'='*60}")


@dataclass
class Config:
  max_speed: float = 1.0
  use_action_t: int = 8
  max_context_len: int = 2608  # GPT2最大上下文长度（训练时的n_ctx）
  # 矩形框配置
  rect_width: int = 200  # 矩形框宽度
  rect_height: int = 150  # 矩形框高度
  rect_offset_bottom: int = 50  # 距离底部的偏移量
  rect_color: tuple = (0, 255, 0)  # 矩形框颜色 (BGR格式)
  rect_thickness: int = 3  # 矩形框线条粗细
  # 规则融合参数
  rule_roi_width: int = 462
  rule_roi_height: int = 295
  rule_roi_bottom_offset: int = 30
  rule_turn_threshold: float = 0.015
  rule_stop_threshold: float = 0.35
  rule_forward_threshold: float = 0.01
  rule_weight_base: float = 0.0
  rule_weight_gain: float = 1.2
  rule_weight_max: float = 0.85
  rule_weight_smooth: float = 0.4
  rule_override_threshold: float = 0.55


GPT_ONNX_PATH = Path(r"/home/canpan/commavq_training/bodyjim/examples/") / 'gpt2.onnx'
TOKENIZER_ONNX_PATH = Path(r"/home/canpan/commavq_training/bodyjim/examples") / 'encoder.onnx'
GPT_ENGINE_PATH = Path(Path(r"/home/canpan/commavq_training/bodyjim/examples")) / 'tensorrt_engines' / 'gpt2.trt'
TOKENIZER_ENGINE_PATH = Path(Path(r"/home/canpan/commavq_training/bodyjim/examples")) / 'tensorrt_engines' / 'encoder.trt'

INPUT_SHAPE = (256, 160)
FRAME_TOKENS = 163
FPS = 5
CAMERA_FPS = 20

WHEEL_SPEEDS_RANGE = [-150, 150]
WHEEL_SPEEDS_VOCAB_SIZE = 512
WHEEL_SPEED_BINS = np.linspace(WHEEL_SPEEDS_RANGE[0], WHEEL_SPEEDS_RANGE[1], WHEEL_SPEEDS_VOCAB_SIZE)
DEBUG_LOG_PATH = Path(__file__).parent / "context_debug.log"


class TensorRTEngine:
  """TensorRT 引擎包装器"""
  
  def __init__(self, engine_path: Path):
    self.logger = trt.Logger(trt.Logger.WARNING)
    
    # 加载引擎
    print(f"加载 TensorRT 引擎: {engine_path.name}")
    with open(engine_path, 'rb') as f:
      runtime = trt.Runtime(self.logger)
      self.engine = runtime.deserialize_cuda_engine(f.read())
    
    if self.engine is None:
      raise RuntimeError(f"无法加载引擎: {engine_path}")
    
    self.context = self.engine.create_execution_context()
    self.stream = cuda.Stream()
    
    # 准备输入输出缓冲区
    self.inputs = {}
    self.outputs = {}
    self.bindings = []
    self.host_buffers = {}
    self.device_buffers = {}
    
    # 定义最大缓冲区大小（用于动态shape）
    MAX_CONTEXT_LEN = 4096  # GPT2最大上下文长度
    MAX_BATCH_SIZE = 1
    
    for i in range(self.engine.num_io_tensors):
      name = self.engine.get_tensor_name(i)
      dtype = trt.nptype(self.engine.get_tensor_dtype(name))
      shape = self.engine.get_tensor_shape(name)
      
      # 🔧 修复：处理动态shape（包含-1）
      is_dynamic = any(dim == -1 for dim in shape)
      
      if is_dynamic:
        # 为动态输入分配最大缓冲区
        max_shape = []
        for dim in shape:
          if dim == -1:
            # 假设是序列长度维度
            max_shape.append(MAX_CONTEXT_LEN)
          else:
            max_shape.append(dim)
        size = trt.volume(max_shape)
        print(f"  🔍 动态输入 '{name}': shape={shape} -> 最大shape={max_shape}, size={size}")
      else:
        size = trt.volume(shape)
      
      # 分配内存
      host_mem = cuda.pagelocked_empty(size, dtype)
      device_mem = cuda.mem_alloc(host_mem.nbytes)
      
      self.host_buffers[name] = host_mem
      self.device_buffers[name] = device_mem
      self.bindings.append(int(device_mem))
      
      if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        self.inputs[name] = (host_mem, device_mem, shape, dtype)
      else:
        self.outputs[name] = (host_mem, device_mem, shape, dtype)
    
    print(f"  ✅ 引擎已加载 - 输入: {len(self.inputs)}, 输出: {len(self.outputs)}")
  
  def infer(self, input_data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """执行推理"""
    # 将输入数据复制到 GPU
    for name, data in input_data.items():
      if name not in self.inputs:
        raise ValueError(f"未知输入: {name}")
      
      host_mem, device_mem, shape, dtype = self.inputs[name]
      
      # 🔧 修复：为动态输入设置实际shape
      is_dynamic = any(dim == -1 for dim in shape)
      if is_dynamic:
        actual_shape = data.shape
        self.context.set_input_shape(name, actual_shape)
      
      # 确保数据形状和类型正确
      data = np.asarray(data, dtype=dtype).ravel()
      
      # 🔧 修复：检查缓冲区大小
      if data.size > host_mem.size:
        raise ValueError(f"输入数据太大: {name} 需要 {data.size} 元素，但缓冲区只有 {host_mem.size} 元素")
      
      np.copyto(host_mem[:data.size], data)
      cuda.memcpy_htod_async(device_mem, host_mem[:data.size], self.stream)
    
    # 执行推理
    for name in self.inputs.keys():
      self.context.set_tensor_address(name, int(self.device_buffers[name]))
    for name in self.outputs.keys():
      self.context.set_tensor_address(name, int(self.device_buffers[name]))
    
    self.context.execute_async_v3(stream_handle=self.stream.handle)
    
    # 获取输出
    results = {}
    for name, (host_mem, device_mem, shape, dtype) in self.outputs.items():
      # 🔧 修复：获取实际输出shape（处理动态维度）
      is_dynamic = any(dim == -1 for dim in shape)
      if is_dynamic:
        actual_shape = self.context.get_tensor_shape(name)
      else:
        actual_shape = shape
      
      # 计算实际数据大小
      actual_size = trt.volume(actual_shape)
      
      cuda.memcpy_dtoh_async(host_mem[:actual_size], device_mem, self.stream)
      self.stream.synchronize()
      results[name] = host_mem[:actual_size].reshape(actual_shape).copy()
    
    return results
  
  def __del__(self):
    """清理资源"""
    for device_mem in self.device_buffers.values():
      device_mem.free()


class TensorRTGPTRunner:
  def __init__(self, config: Config = Config()):
    self.config = config
    self.perf_tracker = PerformanceTracker()
    
    # 检查引擎是否存在
    if not TOKENIZER_ENGINE_PATH.exists() or not GPT_ENGINE_PATH.exists():
      print("\n❌ 错误：TensorRT 引擎未找到")
      print("\n请先转换 ONNX 模型：")
      print("  python examples/convert_to_tensorrt.py")
      print("\n这需要在 Jetson Thor 上运行（需要目标硬件）")
      raise FileNotFoundError("TensorRT 引擎未找到")
    
    # 加载引擎
    print("\n🚀 初始化 TensorRT 引擎...")
    self.tokenizer_engine = TensorRTEngine(TOKENIZER_ENGINE_PATH)
    self.gpt_engine = TensorRTEngine(GPT_ENGINE_PATH)
    
    # 获取输入输出名称
    self.tokenizer_input_name = list(self.tokenizer_engine.inputs.keys())[0]
    self.tokenizer_output_name = list(self.tokenizer_engine.outputs.keys())[0]
    
    # 🔧 修复：正确识别GPT的多个输入
    gpt_input_names = list(self.gpt_engine.inputs.keys())
    
    # 查找input_ids（上下文输入，通常shape最大）
    self.gpt_input_ids_name = None
    self.gpt_attention_mask_name = None
    max_context_size = 0
    
    for name in gpt_input_names:
      shape = self.gpt_engine.inputs[name][2]
      # 计算非动态维度的大小
      size = 1
      for dim in shape:
        if dim > 0:
          size *= dim
      
      if size > max_context_size:
        max_context_size = size
        self.gpt_input_ids_name = name
    
    # 如果有多个输入，另一个是attention_mask
    if len(gpt_input_names) > 1:
      for name in gpt_input_names:
        if name != self.gpt_input_ids_name:
          self.gpt_attention_mask_name = name
    
    # 向后兼容：如果代码中使用self.gpt_input_name
    self.gpt_input_name = self.gpt_input_ids_name
    
    self.gpt_output_names = list(self.gpt_engine.outputs.keys())
    
    # 选择动作概率输出（通常是第二个输出，如果有的话）
    self.gpt_plan_output = self.gpt_output_names[1] if len(self.gpt_output_names) > 1 else self.gpt_output_names[0]
    
    # 初始化上下文
    gpt_input_shape = self.gpt_engine.inputs[self.gpt_input_ids_name][2]
    # 🔧 修复：处理动态shape
    if gpt_input_shape[1] == -1:
      # 动态shape，使用配置的最大值或默认值
      context_size = getattr(config, 'max_context_len', 2608)
      print(f"  🔍 检测到动态上下文，使用最大长度: {context_size}")
    else:
      context_size = gpt_input_shape[1]
    
    self.context = np.zeros((1, context_size), dtype=np.int64)
    self.last_action = np.zeros((1, 1), dtype=np.int64)
    
    print(f"✅ TensorRT 初始化完成")
    print(f"   GPT输入: {len(gpt_input_names)}个 - {gpt_input_names}")
    print(f"   - input_ids: {self.gpt_input_ids_name}, shape={self.gpt_engine.inputs[self.gpt_input_ids_name][2]}")
    if self.gpt_attention_mask_name:
      print(f"   - attention_mask: {self.gpt_attention_mask_name}, shape={self.gpt_engine.inputs[self.gpt_attention_mask_name][2]}")
    print(f"   上下文大小: {context_size}")
    print(f"   GPT 输出: {self.gpt_plan_output}")
  
  def tokenize_frame(self, img: np.ndarray) -> np.ndarray:
    """使用 TensorRT tokenizer 处理图像"""
    img = cv2.resize(img, INPUT_SHAPE)
    img = np.expand_dims(img.astype(np.float32), 0)
    img = img.transpose(0, 3, 1, 2)  # NHWC -> NCHW
    
    outputs = self.tokenizer_engine.infer({self.tokenizer_input_name: img})
    tokens = outputs[self.tokenizer_output_name]
    return tokens.reshape(1, -1)
  
  def tokenize_wheel_speed(self, speed: np.ndarray) -> np.ndarray:
    speed = np.clip(speed, WHEEL_SPEEDS_RANGE[0], WHEEL_SPEEDS_RANGE[1])
    return np.digitize(speed, WHEEL_SPEED_BINS, right=True)
  
  def detokenize_actions(self, actions: np.ndarray) -> np.ndarray:
    actions = np.clip(actions, 0, 9 - 1)
    ad, ws = np.divmod(actions, 3)
    return np.concatenate([ws, ad], axis=-1)
  
  def wasd_to_xy(self, wasd: np.ndarray) -> list[float]:
    ws, ad = wasd[0], wasd[1]
    action = [0.0, 0.0]
    if ws == 0:
      action[0] += -1.0 * self.config.max_speed
    elif ws == 2:
      action[0] += 1.0 * self.config.max_speed
    if ad == 2:
      action[1] += 1 * self.config.max_speed
    elif ad == 0:
      action[1] += -1 * self.config.max_speed
    return action
  
  def run(self, img: np.ndarray, wheel_speeds: dict, return_preprocessed: bool = False) -> tuple:
    """执行推理
    
    Args:
      img: 原始图像
      wheel_speeds: 车轮速度
      return_preprocessed: 是否返回预处理后的图像
      
    Returns:
      如果 return_preprocessed=False: (action, plan)
      如果 return_preprocessed=True: (action, plan, preprocessed_img)
    """
    start_time = time.perf_counter()
    
    # Tokenize 输入
    tokenizer_start = time.perf_counter()
    
    # 预处理图像（encoder.trt 的输入）
    preprocessed_img = None
    if return_preprocessed:
      preprocessed_img = cv2.resize(img, INPUT_SHAPE)
      preprocessed_img = np.expand_dims(preprocessed_img.astype(np.float32), 0)
      preprocessed_img = preprocessed_img.transpose(0, 3, 1, 2)  # NHWC -> NCHW
    
    img_tokens = self.tokenize_frame(img)
    wheel = np.array([wheel_speeds["fl"]*50.0, wheel_speeds["fr"]*50.0])
    wheel_tokens = np.expand_dims(self.tokenize_wheel_speed(wheel), 0)
    tokens = np.concatenate([img_tokens, wheel_tokens], axis=1)
    tokenizer_time = time.perf_counter() - tokenizer_start
    
    # 更新上下文
    self.context = np.concatenate([self.context[:, FRAME_TOKENS:], self.last_action, tokens], axis=1)
    
    # GPT 推理
    gpt_start = time.perf_counter()
    
    # 🔧 修复：传递所有必需的输入
    gpt_inputs = {self.gpt_input_ids_name: self.context}
    if self.gpt_attention_mask_name:
      # 创建attention_mask（全1，表示所有token都有效）
      attention_mask = np.ones_like(self.context, dtype=np.int64)
      gpt_inputs[self.gpt_attention_mask_name] = attention_mask
    
    outputs = self.gpt_engine.infer(gpt_inputs)
    plan_probs = outputs[self.gpt_plan_output].reshape(16, 9)
    gpt_time = time.perf_counter() - gpt_start
    
    # 选择动作
    plan = np.argmax(plan_probs, axis=1).reshape(-1, 1)
    action = plan[self.config.use_action_t]
    self.last_action = action.reshape(1, 1)
    plan = self.detokenize_actions(plan)
    
    # 记录性能
    total_time = time.perf_counter() - start_time
    self.perf_tracker.record(total_time, tokenizer_time, gpt_time)
    
    if return_preprocessed:
      return plan[self.config.use_action_t], plan, preprocessed_img
    else:
      return plan[self.config.use_action_t], plan


def get_manual_action(config: Config) -> tuple[list[float], bool, bool, list[str]]:
  """
  从键盘获取手动控制动作
  返回: (action, is_manual, is_stop, pressed_keys) - action 是控制指令，is_manual 指示是否有按键按下，is_stop 指示是否按下停止键，pressed_keys 是按下的WASD键列表
  """
  action = [0.0, 0.0]
  is_manual = False
  is_stop = False
  pressed_keys = []
  
  keys = pygame.key.get_pressed()
  
  # 检测 Q 键 - 停车
  if keys[pygame.K_q]:
    is_stop = True
    return action, True, is_stop, pressed_keys
  
  # 检测 WASD 键
  if keys[pygame.K_w]:
    action[0] += -1.0 * config.max_speed
    is_manual = True
    pressed_keys.append('w')
  if keys[pygame.K_s]:
    action[0] += 1.0 * config.max_speed
    is_manual = True
    pressed_keys.append('s')
  if keys[pygame.K_a]:
    action[1] += 1.0 * config.max_speed
    is_manual = True
    pressed_keys.append('a')
  if keys[pygame.K_d]:
    action[1] += -1.0 * config.max_speed
    is_manual = True
    pressed_keys.append('d')
  
  return action, is_manual, is_stop, pressed_keys


def overlay_wasd(image, wasd_tokens, position=(100, 200), font=cv2.FONT_HERSHEY_SIMPLEX,
                 font_scale=8, color=(255, 127, 14), thickness=10):
  sizes = {}
  for c in [' ', 'W', 'A', 'S', 'D']:
    w, h = cv2.getTextSize(c, font, font_scale, thickness)[0]
    sizes[c] = {"width": w, "height": h}
  
  ws_token_to_char = {0: 'W', 2: 'S', 1: None}
  ad_token_to_char = {2: 'A', 0: 'D', 1: None}
  
  interline_margin = 5
  positions = {}
  asd_position = (position[0], position[1] + sizes["W"]["height"] + interline_margin)
  positions["W"] = (position[0] + sizes[" "]["width"], position[1])
  positions["A"] = (asd_position[0], asd_position[1])
  positions["S"] = (positions["A"][0] + sizes["A"]["width"], asd_position[1])
  positions["D"] = (positions["S"][0] + sizes["S"]["width"], asd_position[1])
  
  for c in ['W', 'A', 'S', 'D']:
    image = cv2.putText(image, c, positions[c], font, font_scale, (255, 255, 255), thickness)
  
  char_to_print = [ws_token_to_char[wasd_tokens[0]], ad_token_to_char[wasd_tokens[1]]]
  for c in char_to_print:
    if c is not None:
      image = cv2.putText(image, c, positions[c], font, font_scale, color, thickness)
  return image


def overlay_plan_actions_vertical(image: np.ndarray, plan, config: Config,
                                  panel_width: int = 220, cell_height: int = 50,
                                  margin: int = 20, header_height: int = 60):
  """在图像右侧竖直显示未来16步动作，并高亮当前动作"""
  if plan is None or len(plan) == 0:
    return image

  steps = int(min(len(plan), 16))
  if steps == 0:
    return image

  height, width = image.shape[:2]
  start_x = max(0, width - panel_width - margin)
  start_y = 80

  panel_height = header_height + steps * cell_height + 20

  overlay = image.copy()
  cv2.rectangle(overlay,
                (start_x - 10, start_y - header_height),
                (width - margin, min(height - margin, start_y - header_height + panel_height)),
                (0, 0, 0),
                -1)
  cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)

  header_text = "Future Plan"
  cv2.putText(image, header_text,
              (start_x + 10, start_y - header_height + 35),
              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

  ws_map = {0: 'W', 1: '-', 2: 'S'}
  ad_map = {0: 'D', 1: '|', 2: 'A'}

  current_idx = int(np.clip(config.use_action_t, 0, steps - 1))

  ordered_indices = list(range(steps - 1, -1, -1))

  for display_idx, idx in enumerate(ordered_indices):
    cell_top = start_y + display_idx * cell_height
    cell_bottom = cell_top + cell_height - 5

    is_current = (idx == current_idx)
    rect_color = (0, 180, 255) if is_current else (45, 45, 45)
    text_color = (0, 0, 0) if is_current else (255, 255, 255)

    cv2.rectangle(image,
                  (start_x, cell_top),
                  (width - margin, cell_bottom),
                  rect_color,
                  -1)

    ws = int(plan[idx][0]) if idx < len(plan) else 1
    ad = int(plan[idx][1]) if idx < len(plan) else 1

    ws_str = ws_map.get(ws, '?')
    ad_str = ad_map.get(ad, '?')
    text = f"{idx + 1:02d}  {ws_str} + {ad_str}"

    text_y = cell_top + cell_height // 2 + 12
    cv2.putText(image, text,
                (start_x + 18, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)

  return image


def xy_to_wasd_tokens(action_xy: np.ndarray, config: Config,
                      linear_threshold: float = None,
                      angular_threshold: float = None) -> np.ndarray:
  """根据连续动作向量反推离散 WASD token"""
  if action_xy is None or len(action_xy) != 2:
    return np.array([1, 1], dtype=int)

  linear_threshold = linear_threshold or (0.15 * config.max_speed)
  angular_threshold = angular_threshold or (0.15 * config.max_speed)

  ws = 1
  if action_xy[0] <= -linear_threshold:
    ws = 0  # 前进
  elif action_xy[0] >= linear_threshold:
    ws = 2  # 后退

  ad = 1
  if action_xy[1] >= angular_threshold:
    ad = 2  # 向左
  elif action_xy[1] <= -angular_threshold:
    ad = 0  # 向右

  return np.array([int(ws), int(ad)], dtype=int)


def extract_rule_roi(image: np.ndarray, config: Config) -> np.ndarray:
  """提取用于规则评估的底部 ROI"""
  if image is None or image.size == 0:
    return np.zeros((0, 0, 3), dtype=np.uint8)

  height, width = image.shape[:2]
  roi_width = min(config.rule_roi_width, width)
  roi_height = min(config.rule_roi_height, height)

  start_x = max(0, width // 2 - roi_width // 2)
  end_x = min(width, start_x + roi_width)

  start_y = max(0, height - config.rule_roi_bottom_offset - roi_height)
  end_y = min(height, start_y + roi_height)

  if start_y >= end_y or start_x >= end_x:
    return np.zeros((0, 0, 3), dtype=np.uint8)

  return image[start_y:end_y, start_x:end_x].copy()


def detect_obstruction_binary(image: np.ndarray, method: str = 'color_variance') -> np.ndarray:
  """对 ROI 进行遮挡检测，输出二值图"""
  if image is None or image.size == 0:
    return np.zeros((0, 0), dtype=np.uint8)

  gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

  if method == 'adaptive_threshold':
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
  elif method == 'edge_detection':
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.dilate(edges, kernel, iterations=2)
  elif method == 'texture_analysis':
    kernel_size = 9
    kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
    mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    sqr_mean = cv2.filter2D((gray.astype(np.float32)) ** 2, -1, kernel)
    variance = sqr_mean - mean ** 2
    variance = cv2.normalize(variance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(variance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
  else:  # 'color_variance'
    kernel_size = 7
    variances = []
    for channel in range(3):
      channel_data = image[:, :, channel].astype(np.float32)
      kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
      mean = cv2.filter2D(channel_data, -1, kernel)
      sqr_mean = cv2.filter2D(channel_data ** 2, -1, kernel)
      variance = sqr_mean - mean ** 2
      variances.append(variance)

    total_variance = np.sqrt(variances[0] ** 2 + variances[1] ** 2 + variances[2] ** 2)
    total_variance = cv2.normalize(total_variance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(total_variance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

  return binary


def analyze_obstruction_quadrants(binary: np.ndarray) -> dict:
  """统计四象限遮挡率"""
  if binary is None or binary.size == 0:
    return {
      "top_left": 0.0,
      "top_right": 0.0,
      "bottom_left": 0.0,
      "bottom_right": 0.0
    }

  height, width = binary.shape[:2]
  mid_h = height // 2
  mid_w = width // 2

  quadrants = {
    "top_left": binary[:mid_h, :mid_w],
    "top_right": binary[:mid_h, mid_w:],
    "bottom_left": binary[mid_h:, :mid_w],
    "bottom_right": binary[mid_h:, mid_w:]
  }

  ratios = {}
  for name, quad in quadrants.items():
    if quad.size == 0:
      ratios[name] = 0.0
    else:
      ratios[name] = float(np.sum(quad == 255) / quad.size)

  return ratios


def decide_rule_action(metrics: dict, config: Config) -> dict:
  """根据遮挡率决定规则动作，逻辑贴近 roam_roi.py"""
  top_left = metrics.get("top_left", 0.0)
  top_right = metrics.get("top_right", 0.0)
  bottom_left = metrics.get("bottom_left", 0.0)
  bottom_right = metrics.get("bottom_right", 0.0)

  turn_threshold = max(config.rule_turn_threshold, 1e-4)
  forward_threshold = max(config.rule_forward_threshold, 1e-4)

  left_blocked = top_left >= turn_threshold
  right_blocked = top_right >= turn_threshold
  front_close_blocked = max(bottom_left, bottom_right) >= config.rule_stop_threshold
  both_blocked = left_blocked and right_blocked and max(top_left, top_right) >= config.rule_stop_threshold

  risk = max(top_left, top_right, bottom_left, bottom_right)

  if front_close_blocked:
    action_tokens = np.array([2, 1], dtype=int)  # 后退/停车
    reason = "近距离遮挡，执行停车/后退"
    override = True
  elif both_blocked:
    action_tokens = np.array([2, 1], dtype=int)  # 后退/停车
    reason = "左右视野均被遮挡，执行停车/后退"
    override = True
  elif right_blocked and not left_blocked:
    action_tokens = np.array([0, 2], dtype=int)  # W + A
    reason = "右侧检测到遮挡，左转避让"
    override = False
  elif left_blocked and not right_blocked:
    action_tokens = np.array([0, 0], dtype=int)  # W + D
    reason = "左侧检测到遮挡，右转避让"
    override = False
  elif max(top_left, top_right) <= forward_threshold:
    action_tokens = np.array([0, 1], dtype=int)
    reason = "前方无遮挡，保持前进"
    override = False
  else:
    action_tokens = np.array([0, 1], dtype=int)
    reason = "轻微遮挡，保持谨慎前进"
    override = False

  override = override or (risk >= config.rule_override_threshold)

  return {
    "action_tokens": action_tokens,
    "reason": reason,
    "risk": float(risk),
    "override": override,
    "metrics": metrics
  }


def evaluate_rule_response(image: np.ndarray, config: Config,
                           method: str = 'color_variance') -> dict:
  """综合评估遮挡并给出规则动作"""
  roi = extract_rule_roi(image, config)
  roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB) if roi.size != 0 else roi
  binary = detect_obstruction_binary(roi_rgb, method)
  metrics = analyze_obstruction_quadrants(binary)
  decision = decide_rule_action(metrics, config)
  decision.update({
    "roi": roi,
    "binary": binary
  })
  return decision


def describe_wasd_tokens(tokens: np.ndarray) -> str:
  """将 WASD token 转换为易读字符串"""
  ws_map = {0: 'W', 1: 'Idle', 2: 'S'}
  ad_map = {0: 'D', 1: 'Straight', 2: 'A'}
  if tokens is None or len(tokens) != 2:
    return "Unknown"
  ws_desc = ws_map.get(int(tokens[0]), 'Unknown')
  ad_desc = ad_map.get(int(tokens[1]), 'Unknown')
  return f"{ws_desc} + {ad_desc}"


def overlay_rule_fusion(image: np.ndarray, fusion_state: dict, position=(1400, 360),
                        font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1.4,
                        color=(255, 255, 0), thickness=2):
  """显示规则融合状态"""
  if fusion_state is None:
    return image

  weight = fusion_state.get("weight", 0.0)
  risk = fusion_state.get("risk", 0.0)
  reason = fusion_state.get("reason", "")
  override = fusion_state.get("override", False)
  rule_tokens = fusion_state.get("rule_action")
  metrics = fusion_state.get("metrics", {})
  source_label = fusion_state.get("source", "")
  executed_source = fusion_state.get("executed_source", "")
  executed_tokens = fusion_state.get("executed_tokens")
  fused_tokens = fusion_state.get("fused_tokens")
  gpt_tokens = fusion_state.get("gpt_tokens")

  line_height = int(40 * font_scale)
  y = position[1]

  status_color = (0, 0, 255) if override else color
  cv2.putText(image, f"Source: {source_label}", (position[0], y), font, font_scale, status_color, thickness)
  y += line_height
  cv2.putText(image, f"Weight: {weight:.2f}  Risk: {risk:.2f}", (position[0], y), font, font_scale, status_color, thickness)
  y += line_height
  cv2.putText(image, f"Rule Suggest: {describe_wasd_tokens(rule_tokens)}", (position[0], y), font, font_scale - 0.2, color, max(1, thickness - 1))
  y += line_height
  cv2.putText(image, f"GPT Plan: {describe_wasd_tokens(gpt_tokens)}", (position[0], y), font, font_scale - 0.2, color, max(1, thickness - 1))
  y += line_height
  cv2.putText(image, f"Fused Next: {describe_wasd_tokens(fused_tokens)}", (position[0], y), font, font_scale - 0.2, color, max(1, thickness - 1))
  y += line_height
  cv2.putText(image, f"Executed: {describe_wasd_tokens(executed_tokens)} ({executed_source})", (position[0], y), font, font_scale - 0.2, color, max(1, thickness - 1))
  y += line_height
  cv2.putText(image, f"Reason: {reason[:30]}" + ("..." if len(reason) > 30 else ""), (position[0], y), font, font_scale - 0.2, color, max(1, thickness - 1))
  y += line_height

  tl = metrics.get("top_left", 0.0)
  tr = metrics.get("top_right", 0.0)
  cv2.putText(image, f"TL/TR: {tl:.2f}/{tr:.2f}", (position[0], y), font, font_scale - 0.2, color, max(1, thickness - 1))
  y += line_height
  bl = metrics.get("bottom_left", 0.0)
  br = metrics.get("bottom_right", 0.0)
  cv2.putText(image, f"BL/BR: {bl:.2f}/{br:.2f}", (position[0], y), font, font_scale - 0.2, color, max(1, thickness - 1))

  return image


def draw_bottom_center_rect(image: np.ndarray, config: Config) -> np.ndarray:
  """在图像底部居中绘制矩形框
  
  Args:
    image: 输入图像
    config: 配置对象，包含矩形框的尺寸、位置和颜色信息
  
  Returns:
    绘制了矩形框的图像
  """
  height, width = image.shape[:2]
  
  # 计算矩形框的中心位置（底部居中）
  rect_center_x = width // 2
  rect_bottom_y = height - config.rect_offset_bottom
  
  # 计算矩形框的左上角和右下角坐标
  x1 = rect_center_x - config.rect_width // 2
  y1 = rect_bottom_y - config.rect_height
  x2 = rect_center_x + config.rect_width // 2
  y2 = rect_bottom_y
  
  # 确保坐标在图像范围内
  x1 = max(0, x1)
  y1 = max(0, y1)
  x2 = min(width - 1, x2)
  y2 = min(height - 1, y2)
  
  # 绘制矩形框
  cv2.rectangle(image, (x1, y1), (x2, y2), config.rect_color, config.rect_thickness)
  
  return image


def overlay_control_mode(image, is_manual: bool, is_stopped: bool = False, position=(100, 50),
                         font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=2.5, thickness=4):
  """在图像上显示当前控制模式"""
  if is_stopped:
    text = "STOPPED"
    color = (0, 0, 255)  # 红色
  elif is_manual:
    text = "MANUAL"
    color = (0, 255, 255)  # 黄色
  else:
    text = "AUTO (GPT-2)"
    color = (0, 255, 0)  # 绿色
  
  cv2.putText(image, text, position, font, font_scale, color, thickness)
  return image


def overlay_performance(image, perf_tracker: PerformanceTracker, position=(1400, 100),
                        font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=2, color=(0, 255, 0), thickness=3):
  """在图像上叠加性能信息"""
  stats = perf_tracker.get_stats()
  if stats:
    y_offset = position[1]
    line_height = 60
    
    # 显示 FPS 和平均延迟
    cv2.putText(image, f"FPS: {stats['fps']:.1f}", (position[0], y_offset), 
                font, font_scale, color, thickness)
    y_offset += line_height
    
    cv2.putText(image, f"Latency: {stats['avg_ms']:.1f}ms", (position[0], y_offset), 
                font, font_scale, color, thickness)
    y_offset += line_height
    
    # 显示分项时间（如果有）
    if stats.get('tokenizer_avg_ms', 0) > 0:
      cv2.putText(image, f"Tok: {stats['tokenizer_avg_ms']:.1f}ms", (position[0], y_offset), 
                  font, font_scale - 0.5, color, thickness - 1)
      y_offset += line_height - 10
      
      cv2.putText(image, f"GPT: {stats['gpt_avg_ms']:.1f}ms", (position[0], y_offset), 
                  font, font_scale - 0.5, color, thickness - 1)
  
  return image


def overlay_plan_info(image, plan, config: Config, position=(50, 400)):
  """在图像上显示当前规划信息"""
  if plan is None or len(plan) == 0:
    return image
  
  font = cv2.FONT_HERSHEY_SIMPLEX
  font_scale = 1.0
  color = (255, 255, 255)
  thickness = 2
  
  # 显示当前执行的动作
  current_step = plan[config.use_action_t]
  ws, ad = current_step[0], current_step[1]
  
  # 转换为可读的动作描述
  ws_desc = {0: "Forward", 1: "Stop", 2: "Backward"}
  ad_desc = {0: "Right", 1: "Straight", 2: "Left"}
  
  action_text = f"Action: {ws_desc.get(ws, 'Unknown')} + {ad_desc.get(ad, 'Unknown')}"
  cv2.putText(image, action_text, position, font, font_scale, color, thickness)
  
  # 显示规划步数信息
  plan_text = f"Plan: Step {config.use_action_t + 1}/16"
  cv2.putText(image, plan_text, (position[0], position[1] + 40), font, font_scale, color, thickness)
  
  return image


def overlay_plan_trajectory(image, plan, config: Config, start_pos=None, scale=80):
  """
  在图像上可视化GPT-2的轨迹规划
  
  Args:
    image: 输入图像
    plan: 16步轨迹规划，shape=(16, 2)，每步包含[ws, ad]
    config: 配置对象
    start_pos: 轨迹起始位置（图像中心）
    scale: 轨迹缩放因子
  """
  if plan is None or len(plan) == 0:
    return image
  
  # 如果没有指定起始位置，使用图像中下位置
  if start_pos is None:
    height, width = image.shape[:2]
    start_pos = (width // 2, int(height * 0.75))  # 中下位置（75%高度处）
  
  # 当前位置
  current_x, current_y = start_pos
  current_angle = -np.pi/2  # 初始朝向向上（图像坐标系中向上是负Y方向）
  
  # 轨迹点列表
  trajectory_points = [(current_x, current_y)]
  
  # 为每个时间步计算位置
  for i, step in enumerate(plan):
    ws, ad = step[0], step[1]
    
    # 将token转换为实际动作 - 修正方向映射
    action = [0.0, 0.0]
    if ws == 0:  # W - 前进
      action[0] = 1.0 * config.max_speed  # 正值表示前进
    elif ws == 2:  # S - 后退
      action[0] = -1.0 * config.max_speed  # 负值表示后退
    
    if ad == 2:  # A - 左转
      action[1] = -1.0 * config.max_speed  # 负值表示左转
    elif ad == 0:  # D - 右转
      action[1] = 1.0 * config.max_speed  # 正值表示右转
    
    # 计算运动
    forward_speed = action[0]  # 前进速度
    angular_speed = action[1]  # 角速度
    
    # 更新角度
    dt = 0.2  # 假设每步0.2秒
    current_angle += angular_speed * dt
    
    # 更新位置 - 修正坐标系（图像坐标系Y向下为正）
    dx = forward_speed * np.cos(current_angle) * scale * dt
    dy = forward_speed * np.sin(current_angle) * scale * dt
    
    current_x += dx
    current_y += dy
    
    # 确保点在图像范围内
    current_x = max(0, min(image.shape[1] - 1, current_x))
    current_y = max(0, min(image.shape[0] - 1, current_y))
    
    trajectory_points.append((int(current_x), int(current_y)))
  
  # 绘制轨迹 - 增强可见性
  if len(trajectory_points) > 1:
    # 先绘制轨迹的阴影/外边框（更粗的黑线）
    for i in range(len(trajectory_points) - 1):
      alpha = 1.0 - (i / len(trajectory_points))
      thickness = max(3, int(12 * alpha))
      cv2.line(image, trajectory_points[i], trajectory_points[i + 1], (0, 0, 0), thickness)
    
    # 再绘制彩色轨迹线
    for i in range(len(trajectory_points) - 1):
      # 颜色从亮绿色渐变到亮红色（近期到远期）
      alpha = 1.0 - (i / len(trajectory_points))
      # 使用更鲜艳的颜色
      color = (0, int(255 * alpha), int(255 * (1 - alpha)))
      thickness = max(2, int(8 * alpha))
      
      cv2.line(image, trajectory_points[i], trajectory_points[i + 1], color, thickness)
    
    # 绘制方向箭头（每隔几个点）
    for i in range(0, len(trajectory_points) - 1, 3):
      if i + 1 < len(trajectory_points):
        pt1 = trajectory_points[i]
        pt2 = trajectory_points[i + 1]
        
        # 计算箭头方向
        dx = pt2[0] - pt1[0]
        dy = pt2[1] - pt1[1]
        length = np.sqrt(dx*dx + dy*dy)
        
        if length > 5:  # 只在有足够长度时绘制箭头
          # 单位向量
          ux, uy = dx/length, dy/length
          
          # 箭头头部
          arrow_length = 15
          arrow_angle = 0.5
          
          # 箭头的两个边
          x1 = pt2[0] - arrow_length * (ux * np.cos(arrow_angle) - uy * np.sin(arrow_angle))
          y1 = pt2[1] - arrow_length * (uy * np.cos(arrow_angle) + ux * np.sin(arrow_angle))
          x2 = pt2[0] - arrow_length * (ux * np.cos(-arrow_angle) - uy * np.sin(-arrow_angle))
          y2 = pt2[1] - arrow_length * (uy * np.cos(-arrow_angle) + ux * np.sin(-arrow_angle))
          
          # 绘制箭头
          cv2.line(image, pt2, (int(x1), int(y1)), (255, 255, 255), 3)
          cv2.line(image, pt2, (int(x2), int(y2)), (255, 255, 255), 3)
    
    # 绘制起始点（当前位置）- 更大更明显
    cv2.circle(image, trajectory_points[0], 15, (0, 0, 0), -1)  # 黑色阴影
    cv2.circle(image, trajectory_points[0], 12, (255, 255, 255), -1)  # 白色实心圆
    cv2.circle(image, trajectory_points[0], 12, (0, 0, 0), 3)  # 黑色边框
    
    # 绘制当前执行的动作点（use_action_t位置）- 更明显
    if config.use_action_t < len(trajectory_points) - 1:
      action_point = trajectory_points[config.use_action_t + 1]
      cv2.circle(image, action_point, 12, (0, 0, 0), -1)  # 黑色阴影
      cv2.circle(image, action_point, 10, (0, 255, 255), -1)  # 黄色实心圆
      cv2.circle(image, action_point, 10, (0, 0, 0), 3)  # 黑色边框
    
    # 绘制终点 - 更明显
    if len(trajectory_points) > 1:
      cv2.circle(image, trajectory_points[-1], 10, (0, 0, 0), -1)  # 黑色阴影
      cv2.circle(image, trajectory_points[-1], 8, (0, 0, 255), -1)  # 红色实心圆
      cv2.circle(image, trajectory_points[-1], 8, (255, 255, 255), 2)  # 白色边框
  
  # 添加图例 - 使用半透明背景
  legend_x, legend_y = 50, image.shape[0] - 180
  legend_width, legend_height = 300, 150
  
  # 绘制半透明背景
  overlay = image.copy()
  cv2.rectangle(overlay, (legend_x - 10, legend_y - 30), 
                (legend_x + legend_width, legend_y + legend_height), (0, 0, 0), -1)
  cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
  
  cv2.putText(image, "Trajectory Plan:", (legend_x, legend_y), 
              cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
  
  # 当前位置
  cv2.circle(image, (legend_x + 20, legend_y + 35), 12, (255, 255, 255), -1)
  cv2.circle(image, (legend_x + 20, legend_y + 35), 12, (0, 0, 0), 2)
  cv2.putText(image, "Current Position", (legend_x + 45, legend_y + 40), 
              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
  
  # 执行动作
  cv2.circle(image, (legend_x + 20, legend_y + 70), 10, (0, 255, 255), -1)
  cv2.circle(image, (legend_x + 20, legend_y + 70), 10, (0, 0, 0), 2)
  cv2.putText(image, f"Next Action (t={config.use_action_t})", (legend_x + 45, legend_y + 75), 
              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
  
  # 终点
  cv2.circle(image, (legend_x + 20, legend_y + 105), 8, (0, 0, 255), -1)
  cv2.circle(image, (legend_x + 20, legend_y + 105), 8, (255, 255, 255), 2)
  cv2.putText(image, "Plan End", (legend_x + 45, legend_y + 110), 
              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
  
  return image


def roam_with_manual(body_ip: str, config: Config = Config(), image_save_dir: str = None, save_preprocessed: bool = False):
  """混合控制模式主循环
  
  Args:
    body_ip: Body IP 地址
    config: 配置对象
    image_save_dir: 图像保存目录（None=不保存）
    save_preprocessed: 是否同时保存预处理后的图像（encoder.trt的输入）
  """
  env = BodyEnv(body_ip, ["driver"], ["carState"], render_mode="human")
  n_skip_frames = int(CAMERA_FPS / FPS)
  env = LagTracker(SkipFrame(env, n=n_skip_frames), control_freq=FPS)
  obs, _ = env.reset()
  
  print("🚀 加载 TensorRT 模型...")
  runner = TensorRTGPTRunner(config)
  
  # 初始化图像保存器
  image_saver = ImageSaver(image_save_dir, save_preprocessed)
  if image_saver.enabled:
    print(f"✅ 图像保存已启用: {image_saver.save_dir}")
    if save_preprocessed:
      print(f"  📦 也会保存预处理后的图像 (encoder.trt输入)")
  
  print("\n▶️  运行中...")
  print("=" * 60)
  print("🎮 控制说明:")
  print("  W/A/S/D - 手动控制车辆（优先级最高）")
  print("  Q - 发送零速停车")
  print("  松开按键 - 自动切换到 GPT-2 自动驾驶")
  print("  ESC 或关闭窗口 - 退出程序（自动发送零速）")
  print("=" * 60)
  if image_saver.enabled:
    print(f"💾 图像保存: 已启用 -> {image_saver.save_dir}")
  print("💡 提示：性能统计每 100 次推理后打印")
  print("=" * 60)
  
  # 用于跟踪显示的 WASD 动作
  display_wasd = np.array([1, 1])  # 默认中性位置
  is_manual_mode = False
  is_stopped = False
  current_plan = None  # 存储当前的轨迹规划
  final_action = [0.0, 0.0]  # 初始动作
  final_action_source = "初始化"
  preprocessed_img = None  # 预处理图像
  current_wasd_keys = []  # 当前按下的WASD按键
  rule_weight = 0.0  # 规则权重平滑值
  fusion_state = None
  executed_tokens = display_wasd.copy()
  executed_source = final_action_source
  
  try:
    while True:
      env.render()
      
      # 检查退出事件
      for event in pygame.event.get():
        if event.type == pygame.QUIT:
          raise KeyboardInterrupt
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
          raise KeyboardInterrupt
      
      # 获取手动控制输入
      manual_action, is_manual, is_stop, pressed_keys = get_manual_action(config)
      
      # 根据优先级选择动作
      if is_stop:
        # Q 键停车 - 最高优先级
        final_action = [0.0, 0.0]
        final_action_source = "紧急停车"
        is_manual_mode = True
        is_stopped = True
        display_wasd = np.array([1, 1])  # 中性位置
        preprocessed_img = None  # 手动模式不需要预处理图像
        current_wasd_keys = []  # 停车时清空按键
        fusion_state = None
      elif is_manual:
        # 手动控制优先
        final_action = manual_action
        final_action_source = "手动控制"
        is_manual_mode = True
        is_stopped = False
        preprocessed_img = None  # 手动模式不需要预处理图像
        current_wasd_keys = pressed_keys  # 更新当前按键
        fusion_state = None
      else:
        # 使用 GPT-2 自动驾驶
        # 🔥🔥 关键修复：先 step 获取新观测，再进行推理
        # 这样确保推理使用的是干净的新观测，而不是上一轮的旧观测
        is_manual_mode = False
        is_stopped = False
        current_wasd_keys = []  # 自动驾驶模式下清空按键
      
      # 🔥 执行动作，获取新观测（必须在推理之前！）
      executed_tokens = xy_to_wasd_tokens(np.array(final_action, dtype=float), config)
      executed_source = final_action_source
      display_wasd = executed_tokens
      obs, _, _, _, _ = env.step(final_action)
      
      # 🔥 如果是自动驾驶模式，现在才进行推理（使用新观测）
      if not is_manual_mode and not is_stopped:
        # 使用刚刚获取的新观测进行推理
        clean_img = obs["cameras"]["driver"].copy()
        
        if image_saver.enabled and image_saver.save_preprocessed:
          # 需要预处理图像
          result = runner.run(clean_img, obs["carState"]["wheelSpeeds"], return_preprocessed=True)
          gpt_wasd, plan, preprocessed_img = result
        else:
          # 不需要预处理图像
          gpt_wasd, plan = runner.run(clean_img, obs["carState"]["wheelSpeeds"])
          preprocessed_img = None
        
        # GPT 输出的连续动作
        gpt_xy = np.array(runner.wasd_to_xy(gpt_wasd), dtype=float)

        # 规则评估
        rule_decision = evaluate_rule_response(clean_img, config)
        rule_tokens = rule_decision.get("action_tokens", np.array([0, 1], dtype=int))
        rule_xy = np.array(runner.wasd_to_xy(rule_tokens), dtype=float)

        # 目标权重与平滑
        target_weight = min(config.rule_weight_max,
                            config.rule_weight_base + config.rule_weight_gain * rule_decision.get("risk", 0.0))

        if rule_decision.get("override", False):
          blend_weight = 1.0
          fused_xy = rule_xy
        else:
          blend_weight = rule_weight * config.rule_weight_smooth + target_weight * (1 - config.rule_weight_smooth)
          fused_xy = (1.0 - blend_weight) * gpt_xy + blend_weight * rule_xy

        rule_weight = float(blend_weight)

        if rule_decision.get("override", False):
          source_label = "RULE"
        elif blend_weight <= 1e-3:
          source_label = "GPT"
        elif blend_weight >= 1.0 - 1e-3:
          source_label = "RULE 1"
        else:
          source_label = f"BLEND {blend_weight:.2f}"

        fusion_state = {
          "weight": blend_weight,
          "risk": rule_decision.get("risk", 0.0),
          "override": rule_decision.get("override", False),
          "reason": rule_decision.get("reason", ""),
          "rule_action": rule_tokens,
          "metrics": rule_decision.get("metrics", {}),
          "target_weight": target_weight,
          "source": source_label,
          "executed_source": executed_source,
          "executed_tokens": executed_tokens,
          "fused_tokens": xy_to_wasd_tokens(fused_xy, config),
          "gpt_tokens": gpt_wasd
        }

        # 注意：这里不再执行 final_action，因为已经在上面执行了
        # 这里的动作将用于下一轮循环
        final_action = fused_xy.tolist()
        final_action_source = source_label
        current_plan = plan  # 保存完整的轨迹规划
      else:
        preprocessed_img = None
        fusion_state = None

      # 🔥 获取原始图像（用于保存和显示）
      raw_img = env.unwrapped._last_observation["cameras"]["driver"]
      
      # 在原始图像上绘制矩形框（用于保存）
      raw_img_with_rect = raw_img.copy()
      draw_bottom_center_rect(raw_img_with_rect, config)
      
      # 🔥 创建显示用的副本（使用带矩形框的图像），避免污染原始数据
      img = raw_img_with_rect.copy()
      
      # 在副本上叠加可视化信息
      overlay_control_mode(img, is_manual_mode, is_stopped)  # 控制模式
      overlay_wasd(img, display_wasd)  # WASD 显示
      overlay_performance(img, runner.perf_tracker)  # 性能信息
      
      # 可视化轨迹规划（仅在自动驾驶模式下）
      if not is_manual_mode and not is_stopped and current_plan is not None:
        overlay_plan_trajectory(img, current_plan, config)
        overlay_plan_info(img, current_plan, config)
        overlay_plan_actions_vertical(img, current_plan, config)
        overlay_rule_fusion(img, fusion_state)

      # 🔥 将叠加后的图像写回环境，让 render() 能显示它
      env.unwrapped._last_observation["cameras"]["driver"] = img
      
      # 每 100 次打印统计（仅统计 GPT-2 推理）
      if not is_manual_mode and runner.perf_tracker.total_inferences % 100 == 0 and runner.perf_tracker.total_inferences > 0:
        runner.perf_tracker.print_stats()
  
  except KeyboardInterrupt:
    print("\n\n🛑 停止运行")
    if runner.perf_tracker.total_inferences > 0:
      runner.perf_tracker.print_stats()
    
    # 打印图像保存统计
    if image_saver.enabled:
      stats = image_saver.get_stats()
      print(f"\n📊 图像保存统计:")
      print(f"  - 总帧数: {stats['total_frames']}")
      print(f"  - 保存位置: {stats['save_dir']}")
  finally:
    # 退出前发送零速停车
    print("🛑 发送零速停车指令...")
    try:
      env.step([0.0, 0.0])
      time.sleep(0.1)  # 确保指令发送
    except:
      pass
    env.close()
    print("✅ 车辆已停止，程序退出")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
    "混合控制：手动 WASD + TensorRT GPT-2 自动驾驶 + 图像保存",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
示例:
  # 基本运行（不保存图像）
  python roam_with_manual_plan_control.py 192.168.100.49
  
  # 保存原始图像到指定目录
  python roam_with_manual_plan_control.py 192.168.100.49 --downimg ./output
  
  # 自定义速度和保存图像
  python roam_with_manual_plan_control.py 192.168.100.49 --max-speed 0.8 --downimg ./data

  # 自定义矩形框参数
  python roam_with_manual_plan_img_control.py 192.168.100.49 --downimg ./output \
  --rect-width 460 --rect-height 300 --rect-offset-bottom 30
    """
  )
  parser.add_argument("body_ip", help="body 的 IP 地址")
  parser.add_argument("--max-speed", type=float, default=Config.max_speed, dest="max_speed",
                      help="最大速度（默认: 1.0）")
  parser.add_argument("--use-action-t", type=int, default=Config.use_action_t, dest="use_action_t",
                      help="使用的动作索引（默认: 8）")
  parser.add_argument("--downimg", type=str, default=None, dest="image_save_dir",
                      help="保存原始图像的目录（例如: ./output）。不指定则不保存图像")
  parser.add_argument("--save-preprocessed", action="store_true", dest="save_preprocessed",
                      help="同时保存预处理后的图像（encoder.trt的输入，256x160）")
  parser.add_argument("--rect-width", type=int, default=Config.rect_width, dest="rect_width",
                      help="矩形框宽度（默认: 200）")
  parser.add_argument("--rect-height", type=int, default=Config.rect_height, dest="rect_height",
                      help="矩形框高度（默认: 150）")
  parser.add_argument("--rect-offset-bottom", type=int, default=Config.rect_offset_bottom, dest="rect_offset_bottom",
                      help="矩形框距离底部的偏移量（默认: 50）")
  parser.add_argument("--rule-turn-threshold", type=float, default=Config.rule_turn_threshold,
                      help="左右遮挡差触发转向的阈值 (0-1) (默认: 0.08)")
  parser.add_argument("--rule-stop-threshold", type=float, default=Config.rule_stop_threshold,
                      help="任何象限遮挡率超过该阈值时建议停车/后退 (默认: 0.35)")
  parser.add_argument("--rule-forward-threshold", type=float, default=Config.rule_forward_threshold,
                      help="前方遮挡率低于该阈值视为畅通 (默认: 0.02)")
  parser.add_argument("--rule-weight-base", type=float, default=Config.rule_weight_base,
                      help="规则权重基值，用于风险加权 (默认: 0.0)")
  parser.add_argument("--rule-weight-gain", type=float, default=Config.rule_weight_gain,
                      help="风险到权重的增益系数 (默认: 1.2)")
  parser.add_argument("--rule-weight-max", type=float, default=Config.rule_weight_max,
                      help="规则融合权重的最大值 (默认: 0.85)")
  parser.add_argument("--rule-weight-smooth", type=float, default=Config.rule_weight_smooth,
                      help="规则权重平滑系数 (0-1, 越大越依赖历史) (默认: 0.4)")
  parser.add_argument("--rule-override-threshold", type=float, default=Config.rule_override_threshold,
                      help="风险超过该阈值时规则直接接管 (默认: 0.55)")
  args = parser.parse_args()

  config = Config(
    max_speed=args.max_speed, 
    use_action_t=args.use_action_t,
    rect_width=args.rect_width,
    rect_height=args.rect_height,
    rect_offset_bottom=args.rect_offset_bottom,
    rule_turn_threshold=args.rule_turn_threshold,
    rule_stop_threshold=args.rule_stop_threshold,
    rule_forward_threshold=args.rule_forward_threshold,
    rule_weight_base=args.rule_weight_base,
    rule_weight_gain=args.rule_weight_gain,
    rule_weight_max=args.rule_weight_max,
    rule_weight_smooth=args.rule_weight_smooth,
    rule_override_threshold=args.rule_override_threshold
  )
  
  print(f"🚀 启动参数：")
  print(f"  - 最大速度：{config.max_speed}")
  print(f"  - 规则转向阈值：{config.rule_turn_threshold}")
  print(f"  - 规则停车阈值：{config.rule_stop_threshold}")
  print(f"  - 规则前进阈值：{config.rule_forward_threshold}")
  print(f"  - 规则权重基值：{config.rule_weight_base}")
  print(f"  - 规则权重增益：{config.rule_weight_gain}")
  print(f"  - 规则权重最大值：{config.rule_weight_max}")
  print(f"  - 规则权重平滑系数：{config.rule_weight_smooth}")
  print(f"  - 规则直接接管阈值：{config.rule_override_threshold}")
  
  try:
    roam_with_manual(args.body_ip, config, args.image_save_dir, args.save_preprocessed)
  except FileNotFoundError as e:
    print(f"\n{e}")
    print("\n💡 提示：如果还没有转换模型，请运行：")
    print("   python examples/convert_to_tensorrt.py")

