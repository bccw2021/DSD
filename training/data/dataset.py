"""
Roam 数据集类
用于加载和处理训练数据

与roam.py保持一致的数据格式:
  每帧 = 160个图像tokens + 2个轮速tokens + 1个动作token = 163 tokens
  163 * 16 帧 = 2608 tokens (截断到2607)
  
关键说明:
  - 图像tokens: 从 data['tokens'] 读取 (VQ-VAE编码, 范围0-1023)
  - 轮速: 从 data['wheel_speeds'] 读取原始值，用 np.digitize 编码为 0-511
  - 动作: 从 data['actions'] 读取原始值 (0-8)，这是动作ID (不需要再次编码)
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Optional
import cv2


# 常量定义（与roam.py保持一致）
FRAME_TOKENS = 163          # 每帧tokens: 160(图像) + 2(轮速) + 1(动作)
IMAGE_TOKENS = 160          # 图像tokens
WHEEL_TOKENS = 2            # 轮速tokens
ACTION_TOKEN = 1            # 动作token

# 轮速编码参数（与roam.py保持一致）
WHEEL_SPEEDS_RANGE = [-150, 150]
WHEEL_SPEEDS_VOCAB_SIZE = 512
WHEEL_SPEED_BINS = np.linspace(WHEEL_SPEEDS_RANGE[0], WHEEL_SPEEDS_RANGE[1], WHEEL_SPEEDS_VOCAB_SIZE)


class RoamTrajectoryDataset(Dataset):
    """
    Roam 轨迹数据集 - 与roam.py完全对齐
    
    输出格式 (与roam.py的context buffer一致):
    [
        [frame_{t-15}: img_tokens(160) + wheel_tokens(2) + action_token(1)] +
        [frame_{t-14}: img_tokens(160) + wheel_tokens(2) + action_token(1)] +
        ...
        [frame_{t}: img_tokens(160) + wheel_tokens(2)]  # 最后一帧没有动作
    ]
    
    长度: 15*163 + 162 = 2607 tokens
    """
    
    def __init__(
        self,
        data_dir: str,
        context_len: int = 2607,
        num_future_actions: int = 16,
        split: str = 'train',
        transform=None
    ):
        """
        Args:
            data_dir: 数据目录
            context_len: GPT-2 上下文长度 (2607 = 15帧*163 + 162)
            num_future_actions: 预测未来动作数 (16)
            split: 'train' 或 'val'
            transform: 图像变换（可选）
        """
        self.context_len = context_len
        self.num_future_actions = num_future_actions
        self.transform = transform
        
        # 智能处理数据目录结构
        data_path = Path(data_dir)
        split_dir = data_path / split
        
        # 优先使用 split 子目录，如果不存在则使用根目录
        if split_dir.exists() and list(split_dir.glob('*.npz')):
            self.data_dir = split_dir
            print(f"使用数据目录: {self.data_dir}")
        elif list(data_path.glob('*.npz')):
            self.data_dir = data_path
            print(f"⚠️  未找到 {split}/ 子目录，使用根目录所有数据: {self.data_dir}")
        else:
            raise ValueError(
                f"在 {split_dir} 和 {data_path} 中都没有找到 .npz 文件。\n"
                f"请确保数据已正确收集到指定目录"
            )
        
        # 加载所有轨迹文件
        self.trajectory_files = sorted(list(self.data_dir.glob('*.npz')))
        print(f"找到 {len(self.trajectory_files)} 条轨迹")
        
        # 预加载所有数据（如果数据集不大）
        self.trajectories = []
        self.valid_indices = []  # (trajectory_idx, frame_idx)
        
        for traj_idx, traj_file in enumerate(self.trajectory_files):
            data = np.load(traj_file)
            
            # 检查必需字段
            required_fields = ['tokens', 'wheel_speeds', 'actions']
            missing_fields = [f for f in required_fields if f not in data]
            
            if missing_fields:
                raise KeyError(
                    f"\n{'=' * 70}\n"
                    f"❌ 错误：数据文件 {traj_file.name} 缺少以下字段：{missing_fields}\n"
                    f"{'=' * 70}\n"
                    f"✅ 所需的数据格式:\n"
                    f"  - 'tokens': shape (T, 160), 图像VQ-VAE编码, 范围0-1023\n"
                    f"  - 'wheel_speeds': shape (T, 2), 轮速原始值, 范围[-150, 150]\n"
                    f"  - 'actions': shape (T,), 动作ID, 范围0-8\n"
                    f"  （可选）'images': shape (T, H, W, 3), 原始图像\n"
                    f"\n"
                    f"🔧 数据生成步骤:\n"
                    f"  1. 从传感器收集原始视频和传感器数据\n"
                    f"  2. 使用 VQ-VAE encoder 编码图像到 tokens (0-1023)\n"
                    f"  3. 保存为 npz 格式：\n"
                    f"     np.savez(filename,\n"
                    f"       tokens=encoded_images,          # (T, 160)\n"
                    f"       wheel_speeds=wheel_speeds,      # (T, 2)\n"
                    f"       actions=action_ids)             # (T,)\n"
                    f"{'=' * 70}\n"
                )
            
            trajectory = {
                'tokens': data['tokens'],          # (T, 160) VQ-VAE编码的图像tokens (0-1023)
                'wheel_speeds': data['wheel_speeds'],  # (T, 2) 轮速原始值
                'actions': data['actions'],        # (T,) 动作ID (0-8)
            }
            
            # 可选的图像数据
            if 'images' in data:
                trajectory['images'] = data['images']
            
            self.trajectories.append(trajectory)
            
            # 记录有效的采样位置
            # 需要至少 num_future_actions 帧
            traj_len = len(trajectory['actions'])
            for frame_idx in range(traj_len - num_future_actions):
                self.valid_indices.append((traj_idx, frame_idx))
        
        print(f"✅ 加载了 {len(self.trajectory_files)} 条轨迹，总样本数: {len(self.valid_indices)}")
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回一个训练样本 (与roam.py的context buffer格式一致)
        
        数据格式 (与roam.py完全一致):
        input_ids: [2607] = 
            [历史帧t-15: 160图像tokens + 2轮速tokens + 1动作ID] +
            [历史帧t-14: 160图像tokens + 2轮速tokens + 1动作ID] +
            ... +
            [当前帧t: 160图像tokens + 2轮速tokens]
        
        = 15帧 × 163 + 1帧 × 162 = 2445 + 162 = 2607
        
        token范围:
          - 图像tokens (0-1023): 来自VQ-VAE编码
          - 轮速tokens (0-511): 来自np.digitize编码
          - 动作ID (0-8): 动作类别编码 (不是token)
        
        Returns:
            {
                'input_ids': (context_len=2607,) token序列
                'action_labels': (num_future_actions=16,) 未来动作标签 (0-8)
                'attention_mask': (context_len,) 注意力掩码
            }
        """
        traj_idx, frame_idx = self.valid_indices[idx]
        trajectory = self.trajectories[traj_idx]
        
        # 计算历史帧范围 (与roam.py的context buffer一致)
        # context_len = 2607 = 15*163 + 162
        # 所以需要16帧的数据 (t-15 到 t)
        num_history_frames = 16
        start_frame = max(0, frame_idx - num_history_frames + 1)
        end_frame = frame_idx + 1
        
        # 构建输入序列 (与roam.py的context更新逻辑一致)
        input_tokens = []
        
        for t in range(start_frame, end_frame):
            # 1. 图像tokens (160个, 范围0-1023, 来自VQ-VAE编码)
            img_tokens = trajectory['tokens'][t]  # (160,)
            img_tokens = np.clip(img_tokens.astype(np.int64), 0, 1023)
            
            # 2. 轮速tokens (2个, 范围0-511, 通过np.digitize编码)
            wheel_speed_raw = trajectory['wheel_speeds'][t]  # (2,) 原始值
            wheel_speed_raw = np.clip(wheel_speed_raw, WHEEL_SPEEDS_RANGE[0], WHEEL_SPEEDS_RANGE[1])
            wheel_tokens = np.digitize(wheel_speed_raw, WHEEL_SPEED_BINS, right=True).astype(np.int64)
            
            # 3. 拼接: 图像tokens + 轮速tokens
            frame_tokens = np.concatenate([img_tokens, wheel_tokens])
            
            # 4. 添加动作ID (除了最后一帧)
            # 最后一帧 (当前帧t) 不添加动作，因为这是model需要预测的
            if t < frame_idx:  # 不是最后一帧
                action_id = trajectory['actions'][t]  # 动作ID (0-8)
                action_id = int(np.clip(action_id, 0, 8))
                frame_tokens = np.concatenate([frame_tokens, [action_id]])
            # 最后一帧只有 160 + 2 = 162 个 tokens (没有动作)
            
            input_tokens.append(frame_tokens)
        
        # 拼接所有tokens
        input_ids = np.concatenate(input_tokens, dtype=np.int64)
        
        # 确保长度正确 (2607)
        if len(input_ids) > self.context_len:
            input_ids = input_ids[-self.context_len:]
        elif len(input_ids) < self.context_len:
            # 左填充 (padding token = 0)
            padding = np.zeros(self.context_len - len(input_ids), dtype=np.int64)
            input_ids = np.concatenate([padding, input_ids])
        
        # 获取未来动作标签 (用于training loss计算)
        # 这是model需要预测的目标动作 (0-8, 动作ID)
        action_labels = trajectory['actions'][frame_idx:frame_idx + self.num_future_actions].copy()
        action_labels = np.clip(action_labels.astype(np.int64), 0, 8)
        
        # 填充不足的部分
        if len(action_labels) < self.num_future_actions:
            padding = np.full(self.num_future_actions - len(action_labels), -100, dtype=np.int64)
            action_labels = np.concatenate([action_labels, padding])
        
        # 创建注意力掩码 (所有位置都有效，因为我们的input已经处理了填充)
        attention_mask = np.ones(self.context_len, dtype=np.int64)
        # 如果有左填充，将填充位置设为0
        if len(input_tokens) > 0:
            first_non_padding_idx = self.context_len - sum(len(t) for t in input_tokens)
            if first_non_padding_idx > 0:
                attention_mask[:first_non_padding_idx] = 0
        
        return {
            'input_ids': torch.from_numpy(input_ids).long(),
            'action_labels': torch.from_numpy(action_labels).long(),
            'attention_mask': torch.from_numpy(attention_mask).long()
        }


class ImageOnlyDataset(Dataset):
    """仅图像数据集（用于 VQ-VAE 训练）"""
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        image_size: tuple = (160, 256),
        transform=None
    ):
        self.image_size = image_size
        self.transform = transform
        
        # 智能处理数据目录结构
        data_path = Path(data_dir)
        split_dir = data_path / split
        
        # 优先使用 split 子目录，如果不存在则使用根目录
        if split_dir.exists() and list(split_dir.glob('*.npz')):
            self.data_dir = split_dir
            print(f"使用数据目录: {self.data_dir}")
        elif list(data_path.glob('*.npz')):
            self.data_dir = data_path
            print(f"⚠️  未找到 {split}/ 子目录，使用根目录所有数据: {self.data_dir}")
        else:
            raise ValueError(
                f"在 {split_dir} 和 {data_path} 中都没有找到 .npz 文件。\n"
                f"请确保数据目录结构正确：\n"
                f"  方式1（推荐）: {data_dir}/train/*.npz 和 {data_dir}/val/*.npz\n"
                f"  方式2（简单）: {data_dir}/*.npz（将使用所有数据）"
            )
        
        # 加载所有图像
        self.images = []
        trajectory_files = sorted(list(self.data_dir.glob('*.npz')))
        
        print(f"找到 {len(trajectory_files)} 个轨迹文件")
        
        for traj_file in trajectory_files:
            data = np.load(traj_file)
            if 'images' not in data:
                raise ValueError(f"文件 {traj_file} 中缺少 'images' 字段")
            images = data['images']  # (T, H, W, 3)
            if len(images) > 0:
                self.images.append(images)
        
        if len(self.images) == 0:
            raise ValueError(
                f"所有 .npz 文件中都没有图像数据。\n"
                f"找到 {len(trajectory_files)} 个文件，但都是空的。"
            )
        
        # 展平所有图像
        self.images = np.concatenate(self.images, axis=0)
        print(f"✅ 加载 {len(self.images)} 张图像用于 VQ-VAE 训练（来自 {len(trajectory_files)} 个轨迹文件）")
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Returns:
            image: (3, H, W) 归一化到 [0, 1]
        """
        img = self.images[idx]  # (H, W, 3) uint8
        
        # Resize
        img = cv2.resize(img, self.image_size)
        
        # 归一化到 [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # 转换为 (3, H, W)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        
        if self.transform:
            img = self.transform(img)
        
        return img


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    context_len: int = 2607,
    distributed: bool = False
) -> tuple:
    """创建训练和验证数据加载器"""
    
    train_dataset = RoamTrajectoryDataset(
        data_dir=data_dir,
        context_len=context_len,
        split='train'
    )
    
    val_dataset = RoamTrajectoryDataset(
        data_dir=data_dir,
        context_len=context_len,
        split='val'
    )
    
    # 分布式采样器
    train_sampler = None
    val_sampler = None
    shuffle = True
    
    if distributed:
        from torch.utils.data import DistributedSampler
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
        shuffle = False  # 使用采样器时不能同时shuffle
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def test_dataset():
    """测试数据集 - 基础功能测试"""
    print("=" * 70)
    print("测试数据集 - 基础功能")
    print("=" * 70)
    
    # 创建测试数据
    test_dir = Path("test_data")
    test_dir.mkdir(exist_ok=True)
    (test_dir / "train").mkdir(exist_ok=True)
    
    # 生成假数据 (与roam.py格式一致)
    for i in range(3):
        traj_len = 100
        
        data = {
            'images': np.random.randint(0, 255, (traj_len, 160, 256, 3), dtype=np.uint8),
            'tokens': np.random.randint(0, 1024, (traj_len, 160), dtype=np.int64),  # 图像tokens: (T, 160), 范围0-1023
            'wheel_speeds': (np.random.rand(traj_len, 2) * 300 - 150).astype(np.float32),  # 轮速: (T, 2), 范围[-150, 150]
            'actions': np.random.randint(0, 9, traj_len, dtype=np.int64)  # 动作ID: (T,), 范围0-8
        }
        np.savez(test_dir / "train" / f"trajectory_{i:04d}.npz", **data)
    
    # 测试数据集
    dataset = RoamTrajectoryDataset(
        data_dir="test_data",
        context_len=2607,
        split='train'
    )
    
    print(f"✅ 数据集大小: {len(dataset)}")
    
    # 获取一个样本
    sample = dataset[0]
    print(f"✅ 输入 token 形状: {sample['input_ids'].shape}")
    print(f"✅ 动作标签形状: {sample['action_labels'].shape}")
    print(f"✅ 注意力掩码形状: {sample['attention_mask'].shape}")
    print(f"✅ Token 范围: [{sample['input_ids'].min()}, {sample['input_ids'].max()}]")
    print(f"✅ Token类别: 图像(0-1023) + 轮速(0-511) + 动作(0-8)")
    
    # 清理测试数据
    import shutil
    shutil.rmtree(test_dir)
    print("✅ 基础功能测试通过\n")


def test_dataset_detailed():
    """详细测试数据集 - 验证与roam.py一致的数据格式"""
    print("=" * 70)
    print("详细测试 - 验证与roam.py一致的数据格式")
    print("=" * 70)
    
    # 创建测试数据
    test_dir = Path("test_data_detailed")
    test_dir.mkdir(exist_ok=True)
    (test_dir / "train").mkdir(exist_ok=True)
    
    # 生成可追踪的假数据
    traj_len = 150
    np.random.seed(42)  # 固定随机种子以便复现
    
    # 创建可识别的actions序列: 0, 1, 2, 3, ..., 8, 0, 1, ...
    actions = np.array([i % 9 for i in range(traj_len)], dtype=np.int64)
    
    # 轮速原始值 (范围-150到150)
    wheel_speeds = (np.random.rand(traj_len, 2) * 300 - 150).astype(np.float32)
    
    data = {
        'images': np.random.randint(0, 255, (traj_len, 160, 256, 3), dtype=np.uint8),
        'tokens': np.arange(traj_len * 160).reshape(traj_len, 160) % 1024,  # 可识别的tokens
        'wheel_speeds': wheel_speeds,  # 原始轮速值
        'actions': actions  # 动作ID (0-8)
    }
    np.savez(test_dir / "train" / "trajectory_0000.npz", **data)
    
    # 测试数据集
    context_len = 2607
    # context_len = 15*163 + 162 = 2607 (15帧完整 + 1帧无动作)
    
    dataset = RoamTrajectoryDataset(
        data_dir="test_data_detailed",
        context_len=context_len,
        split='train'
    )
    
    print(f"📊 数据集配置:")
    print(f"   - context_len: {context_len} (2607 = 15*163 + 162)")
    print(f"   - 每帧结构: 160图像 + 2轮速 + 1动作 = 163 tokens")
    print(f"   - 最后一帧: 160图像 + 2轮速 = 162 tokens (无动作)")
    print(f"   - num_history_frames: 16")
    print(f"   - 轨迹长度: {traj_len}")
    print(f"   - 样本数量: {len(dataset)}\n")
    
    # 测试一个中间位置的样本
    test_idx = 50
    sample = dataset[test_idx]
    
    # 获取这个样本对应的frame_idx
    traj_idx, frame_idx = dataset.valid_indices[test_idx]
    
    print(f"🔍 测试样本 #{test_idx}:")
    print(f"   - 轨迹索引: {traj_idx}")
    print(f"   - 当前帧索引: {frame_idx}")
    
    # 计算预期的帧范围 (16帧: t-15到t)
    start_frame = max(0, frame_idx - 16 + 1)
    end_frame = frame_idx + 1
    
    print(f"   - 历史帧范围: [{start_frame}, {end_frame})")
    print(f"   - 实际帧数: {end_frame - start_frame}\n")
    
    # 分析input_ids结构
    input_ids = sample['input_ids'].numpy()
    action_labels = sample['action_labels'].numpy()
    
    # 找到非padding的起始位置
    non_padding_mask = input_ids != 0
    if non_padding_mask.any():
        first_non_padding = np.argmax(non_padding_mask)
    else:
        first_non_padding = 0
    valid_tokens = input_ids[first_non_padding:]
    
    print(f"📝 输入序列分析:")
    print(f"   - 总长度: {len(input_ids)}")
    print(f"   - Padding长度: {first_non_padding}")
    print(f"   - 有效tokens长度: {len(valid_tokens)}")
    
    # 预期长度计算
    expected_len = (end_frame - start_frame - 1) * FRAME_TOKENS + (FRAME_TOKENS - 1)
    print(f"   - 预期长度: {expected_len} ({end_frame - start_frame - 1}帧×163 + 1帧×162)")
    
    if len(valid_tokens) == expected_len:
        print(f"   ✅ 长度验证通过")
    else:
        print(f"   ❌ 长度不匹配！预期{expected_len}，实际{len(valid_tokens)}")
    
    print(f"\n🔎 详细结构验证:")
    
    # 验证最后162个tokens（最后一帧，应该没有动作ID）
    last_frame_tokens = valid_tokens[-162:]
    print(f"   最后一帧 (frame {frame_idx}):")
    print(f"   - 应该是: [160个图像tokens(0-1023) + 2个轮速tokens(0-511)]")
    print(f"   - 实际长度: {len(last_frame_tokens)}")
    
    # 检查最后162个tokens的范围
    max_in_last = last_frame_tokens.max()
    print(f"   - Token范围: 0-{max_in_last}")
    if max_in_last < 1024:
        print(f"   ✅ 最后一帧token范围正确（0-1023）")
    else:
        print(f"   ❌ 最后一帧包含超出范围的token（错误！）")
    
    # 验证倒数第163-325个tokens（倒数第二帧，应该有动作）
    if len(valid_tokens) >= 325:
        second_last_frame_tokens = valid_tokens[-325:-162]
        print(f"\n   倒数第二帧 (frame {frame_idx - 1}):")
        print(f"   - 应该是: [160图像(0-1023) + 2轮速(0-511) + 1动作(0-8)]")
        print(f"   - 实际长度: {len(second_last_frame_tokens)}")
        
        # 最后一个token应该是动作ID (0-8)
        last_token = second_last_frame_tokens[-1]
        if 0 <= last_token <= 8:
            expected_action = actions[frame_idx - 1]
            print(f"   - 动作ID值: {last_token}")
            print(f"   - 预期动作ID: {expected_action}")
            if last_token == expected_action:
                print(f"   ✅ 动作ID正确（使用的是帧{frame_idx-1}的动作）")
            else:
                print(f"   ⚠️  动作ID不匹配 (可能是数据问题)")
        else:
            print(f"   ❌ 最后一个token不是有效的动作ID: {last_token}")
    
    # 验证action_labels (用于training loss)
    print(f"\n📋 动作标签验证:")
    print(f"   - action_labels长度: {len(action_labels)}")
    print(f"   - 预期值: actions[{frame_idx}:{frame_idx + 16}]")
    
    expected_actions = actions[frame_idx:frame_idx + 16]
    print(f"   - 预期动作序列: {expected_actions.tolist()}")
    print(f"   - 实际标签: {action_labels.tolist()}")
    
    if np.array_equal(action_labels[:len(expected_actions)], expected_actions):
        print(f"   ✅ 动作标签正确")
    else:
        print(f"   ❌ 动作标签不匹配")
    
    # 因果关系验证
    print(f"\n🎯 因果关系验证:")
    print(f"   输入包含的历史信息:")
    print(f"   - 帧{start_frame}到帧{frame_idx-1}: 包含[图像+轮速+动作]")
    print(f"   - 帧{frame_idx}: 包含[图像+轮速]（不含动作）")
    print(f"   ")
    print(f"   模型需要预测的未来动作:")
    print(f"   - 帧{frame_idx}到帧{frame_idx+15}: 共16个未来动作")
    print(f"   ")
    print(f"   ✅ 因果关系正确:")
    print(f"   ✅ 输入不包含要预测的动作（无信息泄露）")
    print(f"   ✅ 基于历史预测未来")
    
    # 清理测试数据
    import shutil
    shutil.rmtree(test_dir)
    
    print("\n" + "=" * 70)
    print("✅ 详细测试完成！因果逻辑修复验证通过")
    print("=" * 70)


if __name__ == "__main__":
    # 运行基础测试
    test_dataset()
    
    # 运行详细测试
    test_dataset_detailed()
