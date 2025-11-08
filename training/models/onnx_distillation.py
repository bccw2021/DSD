"""
从ONNX模型进行知识蒸馏
利用预训练的Comma.ai GPT-2模型作为教师模型

作者: AI Assistant
日期: 2025-11-08
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Tuple, Optional
import onnxruntime as ort


class ONNXModelWrapper:
    """ONNX模型包装器 - 用于推理"""
    
    def __init__(self, onnx_path: str):
        """
        初始化ONNX模型
        
        Args:
            onnx_path: ONNX模型路径
        """
        self.onnx_path = onnx_path
        self.session = None
        self.input_names = []
        self.output_names = []
        
        self._load_model()
    
    def _load_model(self):
        """加载ONNX模型"""
        try:
            # 优先使用CUDA
            providers = [
                ('CUDAExecutionProvider', {'device_id': 0}),
                'CPUExecutionProvider'
            ]
        except:
            providers = ['CPUExecutionProvider']
        
        self.session = ort.InferenceSession(self.onnx_path, providers=providers)
        
        # 获取输入和输出信息
        self.input_names = [input.name for input in self.session.get_inputs()]
        self.output_names = [output.name for output in self.session.get_outputs()]
        
        print(f"✅ ONNX模型加载成功")
        print(f"   输入: {self.input_names}")
        print(f"   输出: {self.output_names}")
    
    def forward(self, input_ids: np.ndarray) -> Dict[str, np.ndarray]:
        """
        前向推理
        
        Args:
            input_ids: 输入token序列 (batch_size, seq_len)
        
        Returns:
            模型输出
        """
        inputs = {self.input_names[0]: input_ids.astype(np.int64)}
        outputs = self.session.run(self.output_names, inputs)
        
        # 返回为字典
        result = {}
        for name, output in zip(self.output_names, outputs):
            result[name] = output
        
        return result
    
    def get_logits(self, input_ids: np.ndarray) -> np.ndarray:
        """获取logits"""
        outputs = self.forward(input_ids)
        
        # 假设第一个输出是logits
        # 形状应该是 (batch_size, seq_len, vocab_size)
        logits = outputs[self.output_names[0]]
        
        return logits


class DistillationLoss(nn.Module):
    """知识蒸馏损失函数"""
    
    def __init__(self, temperature: float = 4.0, alpha: float = 0.5):
        """
        Args:
            temperature: 蒸馏温度
            alpha: 蒸馏损失权重 (0-1)，1-alpha为任务损失权重
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        计算蒸馏损失
        
        Args:
            student_logits: 学生模型的logits (batch, horizon, action_dim)
            teacher_logits: 教师模型的logits (batch, horizon, action_dim)
            labels: 真实标签 (batch, horizon)
        
        Returns:
            总损失和损失字典
        """
        # 处理输入形状：(batch, horizon, action_dim) 
        # 重塑为 (batch*horizon, action_dim) 用于损失计算
        batch_size, horizon, action_dim = student_logits.shape
        student_logits_flat = student_logits.reshape(batch_size * horizon, action_dim)
        teacher_logits_flat = teacher_logits.reshape(batch_size * horizon, action_dim)
        labels_flat = labels.reshape(-1)
        
        # KL散度损失（蒸馏）
        student_log_probs = F.log_softmax(student_logits_flat / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits_flat / self.temperature, dim=-1)
        
        kl_loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        # 交叉熵损失（任务损失）
        ce_loss = F.cross_entropy(
            student_logits_flat,
            labels_flat,
            ignore_index=-100
        )
        
        # 总损失
        total_loss = self.alpha * kl_loss + (1 - self.alpha) * ce_loss
        
        return total_loss, {
            'total': total_loss.item(),
            'kl_loss': kl_loss.item(),
            'ce_loss': ce_loss.item()
        }


class DistillationTrainer:
    """蒸馏训练器"""
    
    def __init__(
        self,
        student_model: nn.Module,
        teacher_onnx_path: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        temperature: float = 4.0,
        alpha: float = 0.5
    ):
        """
        初始化蒸馏训练器
        
        Args:
            student_model: 学生模型
            teacher_onnx_path: 教师ONNX模型路径
            device: 设备
            temperature: 蒸馏温度
            alpha: 蒸馏损失权重
        """
        self.student_model = student_model.to(device)
        self.teacher_model = ONNXModelWrapper(teacher_onnx_path)
        self.device = device
        self.distillation_loss = DistillationLoss(temperature, alpha)
    
    def train_step(
        self,
        input_ids: torch.Tensor,
        action_labels: torch.Tensor,
        optimizer: torch.optim.Optimizer
    ) -> Dict:
        """
        单个训练步骤
        
        Args:
            input_ids: 输入token序列
            action_labels: 动作标签
            optimizer: 优化器
        
        Returns:
            损失信息
        """
        self.student_model.train()
        
        # 学生模型前向传播
        student_outputs = self.student_model(input_ids, return_dict=True)
        # 模型返回 'plan' (batch, horizon * action_dim) 即 (batch, 144)
        student_plan = student_outputs['plan']  # (batch, 144)
        # 重塑为 (batch, horizon, action_dim) 即 (batch, 16, 9)
        batch_size = student_plan.size(0)
        student_plan_reshaped = student_plan.view(batch_size, 16, 9)
        
        # 教师模型前向传播
        input_ids_np = input_ids.cpu().numpy()
        teacher_outputs = self.teacher_model.forward(input_ids_np)
        # 教师模型输出也需要重塑为 (batch, 16, 9)
        teacher_plan = teacher_outputs[self.teacher_model.output_names[1]] if len(self.teacher_model.output_names) > 1 else teacher_outputs[self.teacher_model.output_names[0]]
        teacher_plan_reshaped = torch.from_numpy(teacher_plan).to(self.device)
        if teacher_plan_reshaped.dim() == 2 and teacher_plan_reshaped.size(-1) == 144:
            teacher_plan_reshaped = teacher_plan_reshaped.view(batch_size, 16, 9)
        
        # 计算蒸馏损失
        loss, loss_dict = self.distillation_loss(
            student_plan_reshaped,
            teacher_plan_reshaped,
            action_labels
        )
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return loss_dict
    
    @torch.no_grad()
    def extract_teacher_features(
        self,
        input_ids: torch.Tensor,
        num_layers_to_extract: int = 4
    ) -> Dict[str, np.ndarray]:
        """
        从教师模型提取特征（中间层输出）
        用于更精细的蒸馏
        
        Args:
            input_ids: 输入token序列
            num_layers_to_extract: 要提取的层数
        
        Returns:
            特征字典
        """
        input_ids_np = input_ids.cpu().numpy()
        outputs = self.teacher_model.forward(input_ids_np)
        
        # 返回所有输出
        features = {}
        for name, output in outputs.items():
            features[name] = output
        
        return features


def compare_onnx_model(onnx_path: str, input_shape: Tuple = (1, 2607)):
    """
    比较ONNX模型和PyTorch模型
    
    Args:
        onnx_path: ONNX模型路径
        input_shape: 输入形状
    """
    print("\n" + "="*80)
    print("🔍 ONNX模型分析")
    print("="*80)
    
    # 加载ONNX模型
    wrapper = ONNXModelWrapper(onnx_path)
    
    # 创建测试输入
    test_input = np.random.randint(0, 1024, input_shape, dtype=np.int64)
    
    print(f"\n📊 模型信息:")
    print(f"   输入形状: {input_shape}")
    
    # 推理
    outputs = wrapper.forward(test_input)
    
    print(f"\n📤 模型输出:")
    for name, output in outputs.items():
        print(f"   {name}: shape={output.shape}, dtype={output.dtype}")
    
    # 获取logits
    logits = wrapper.get_logits(test_input)
    print(f"\n✅ Logits形状: {logits.shape}")
    print(f"   范围: [{logits.min():.4f}, {logits.max():.4f}]")
    
    return wrapper


def demonstrate_distillation():
    """演示知识蒸馏流程"""
    print("\n" + "="*80)
    print("🎓 知识蒸馏演示")
    print("="*80)
    
    # 检查ONNX模型是否存在
    onnx_path = "/Users/liuchuan/canpan/FSD/models/gpt2.onnx"
    if not Path(onnx_path).exists():
        print(f"\n❌ ONNX模型不存在: {onnx_path}")
        print(f"请确保模型文件存在")
        return
    
    # 分析ONNX模型
    wrapper = compare_onnx_model(onnx_path)
    
    # 创建虚拟的学生模型用于演示
    print(f"\n📚 创建虚拟学生模型...")
    
    from gpt2_optimized_mpc import OptimizedMPCGPT2Model, CommaAIGPT2Config
    
    config = CommaAIGPT2Config()
    student_model = OptimizedMPCGPT2Model(config, mode='balanced')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建蒸馏训练器
    trainer = DistillationTrainer(
        student_model=student_model,
        teacher_onnx_path=onnx_path,
        device=device,
        temperature=4.0,
        alpha=0.7  # 70%蒸馏损失，30%任务损失
    )
    
    print(f"✅ 蒸馏训练器创建成功")
    
    # 创建虚拟数据用于演示
    print(f"\n🧪 模拟训练步骤...")
    
    batch_size = 2
    input_ids = torch.randint(0, 1024, (batch_size, 2607), device=device)
    action_labels = torch.randint(0, 9, (batch_size, 16), device=device)
    
    # 创建优化器
    optimizer = torch.optim.Adam(student_model.parameters(), lr=1e-4)
    
    # 模拟训练
    print(f"\n📈 开始模拟训练...")
    for step in range(3):
        try:
            loss_dict = trainer.train_step(input_ids, action_labels, optimizer)
            print(f"\n   Step {step + 1}:")
            print(f"      总损失: {loss_dict['total']:.4f}")
            print(f"      KL损失: {loss_dict['kl_loss']:.4f}")
            print(f"      CE损失: {loss_dict['ce_loss']:.4f}")
        except Exception as e:
            print(f"   ❌ 步骤 {step + 1} 出错: {e}")
    
    print(f"\n✅ 蒸馏演示完成")


def extract_teacher_knowledge():
    """提取教师模型知识"""
    print("\n" + "="*80)
    print("🧠 教师模型知识提取")
    print("="*80)
    
    onnx_path = "/Users/liuchuan/canpan/FSD/models/gpt2.onnx"
    if not Path(onnx_path).exists():
        print(f"❌ ONNX模型不存在: {onnx_path}")
        return
    
    wrapper = ONNXModelWrapper(onnx_path)
    
    # 创建测试输入
    test_input = np.random.randint(0, 1024, (1, 2607), dtype=np.int64)
    
    print(f"\n📥 提取教师模型知识...")
    
    # 推理
    outputs = wrapper.forward(test_input)
    
    print(f"\n✅ 提取的知识:")
    for name, output in outputs.items():
        print(f"   {name}:")
        print(f"      形状: {output.shape}")
        print(f"      数据类型: {output.dtype}")
        print(f"      范围: [{output.min():.4f}, {output.max():.4f}]")
        print(f"      内存占用: {output.nbytes / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("🎓 ONNX模型蒸馏工具")
    print("="*80)
    
    # 1. 分析ONNX模型
    onnx_path = "/Users/liuchuan/canpan/FSD/models/gpt2.onnx"
    if Path(onnx_path).exists():
        compare_onnx_model(onnx_path)
        
        # 2. 提取教师知识
        extract_teacher_knowledge()
        
        # 3. 演示蒸馏
        try:
            demonstrate_distillation()
        except Exception as e:
            print(f"\n⚠️  蒸馏演示出错: {e}")
            print("请确保已安装所需依赖")
    else:
        print(f"\n❌ ONNX模型不存在: {onnx_path}")
        print("请提供ONNX模型文件")
    
    print("\n" + "="*80)

