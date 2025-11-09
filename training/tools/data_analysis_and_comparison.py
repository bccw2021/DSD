"""
数据分析和对比脚本
比较原始数据和通过dataset.py处理的数据

作者: AI Assistant
日期: 2025-11-08
"""

import numpy as np
import torch
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from data.dataset import RoamTrajectoryDataset, WHEEL_SPEED_BINS, WHEEL_SPEEDS_RANGE


def analyze_raw_data(data_path: str):
    """分析原始数据结构"""
    print("\n" + "="*80)
    print("📊 原始数据分析")
    print("="*80)
    
    data = np.load(data_path)
    
    print(f"\n✅ 数据文件: {Path(data_path).name}")
    print(f"\n📋 原始数据字段:")
    
    for key in data.files:
        arr = data[key]
        print(f"\n   {key}:")
        print(f"      形状: {arr.shape}")
        print(f"      数据类型: {arr.dtype}")
        print(f"      范围: [{arr.min():.4f}, {arr.max():.4f}]")
        print(f"      内存占用: {arr.nbytes / 1024 / 1024:.2f} MB")
        
        # 特定字段的额外信息
        if key == 'tokens':
            print(f"      含义: VQ-VAE编码的图像tokens (每帧160个)")
            print(f"      样本值: {arr[0, :10].tolist()}")
        elif key == 'wheel_speeds':
            print(f"      含义: 轮速原始值 (范围-150到150)")
            print(f"      样本值: {arr[0].tolist()}")
        elif key == 'actions':
            print(f"      含义: 动作ID (0-8)")
            print(f"      样本值: {arr[:20].tolist()}")
            print(f"      动作分布: {np.unique(arr, return_counts=True)}")
        elif key == 'images':
            print(f"      含义: 原始图像")
            print(f"      样本范围: [{arr[0].min()}, {arr[0].max()}]")
    
    traj_len = data['actions'].shape[0]
    print(f"\n✅ 轨迹长度: {traj_len} 帧")
    
    return data


def analyze_processed_data(data_path: str, data_dir: str = None):
    """分析处理后的数据"""
    print("\n" + "="*80)
    print("🔄 处理后的数据分析 (通过dataset.py)")
    print("="*80)
    
    # 如果没有指定数据目录，从data_path推断
    if data_dir is None:
        data_dir = str(Path(data_path).parent)
    
    # 创建临时测试目录结构
    test_dir = Path(data_dir) / "test_temp"
    test_dir.mkdir(exist_ok=True)
    (test_dir / "train").mkdir(exist_ok=True)
    
    try:
        # 复制原始数据到测试目录
        raw_data = np.load(data_path)
        np.savez(
            test_dir / "train" / "trajectory_0000.npz",
            **{key: raw_data[key] for key in raw_data.files}
        )
        
        # 创建数据集
        dataset = RoamTrajectoryDataset(
            data_dir=str(test_dir),
            context_len=2607,
            split='train'
        )
        
        print(f"\n✅ 数据集创建成功")
        print(f"   样本总数: {len(dataset)}")
        
        # 获取一个样本
        sample_idx = 0
        sample = dataset[sample_idx]
        
        print(f"\n📝 处理后的单个样本 (索引 {sample_idx}):")
        
        # 获取对应的原始帧索引
        traj_idx, frame_idx = dataset.valid_indices[sample_idx]
        
        print(f"\n   对应原始轨迹: 轨迹 {traj_idx}, 当前帧 {frame_idx}")
        
        input_ids = sample['input_ids'].numpy()
        action_labels = sample['action_labels'].numpy()
        attention_mask = sample['attention_mask'].numpy()
        
        print(f"\n   输入序列 (input_ids):")
        print(f"      形状: {input_ids.shape}")
        print(f"      数据类型: {input_ids.dtype}")
        print(f"      范围: [{input_ids.min()}, {input_ids.max()}]")
        print(f"      非零元素数: {(input_ids != 0).sum()}")
        
        print(f"\n   动作标签 (action_labels):")
        print(f"      形状: {action_labels.shape}")
        print(f"      数据类型: {action_labels.dtype}")
        print(f"      范围: [{action_labels.min()}, {action_labels.max()}]")
        print(f"      样本值: {action_labels.tolist()}")
        
        print(f"\n   注意力掩码 (attention_mask):")
        print(f"      形状: {attention_mask.shape}")
        print(f"      非零元素数: {(attention_mask != 0).sum()}")
        
        return dataset, sample, (traj_idx, frame_idx)
        
    finally:
        # 清理临时目录
        import shutil
        shutil.rmtree(test_dir)


def compare_data(raw_data: dict, dataset: RoamTrajectoryDataset, sample_info: tuple):
    """对比原始数据和处理后的数据"""
    print("\n" + "="*80)
    print("🔍 数据对比分析")
    print("="*80)
    
    traj_idx, frame_idx = sample_info
    trajectory = dataset.trajectories[traj_idx]
    
    # 获取处理后的第一个样本
    sample = dataset[0]
    input_ids = sample['input_ids'].numpy()
    action_labels = sample['action_labels'].numpy()
    
    # 获取对应的帧范围
    num_history_frames = 16
    start_frame = max(0, frame_idx - num_history_frames + 1)
    end_frame = frame_idx + 1
    
    print(f"\n📍 对比范围:")
    print(f"   帧索引: [{start_frame}, {end_frame})")
    print(f"   总帧数: {end_frame - start_frame}")
    
    # 分析input_ids中的tokens
    print(f"\n🔎 输入tokens分析:")
    
    # 找到非padding的起始位置
    non_padding_mask = input_ids != 0
    if non_padding_mask.any():
        first_non_padding = np.argmax(non_padding_mask)
        valid_tokens = input_ids[first_non_padding:]
    else:
        first_non_padding = 0
        valid_tokens = input_ids
    
    print(f"   Padding: {first_non_padding} tokens")
    print(f"   有效tokens: {len(valid_tokens)} tokens")
    
    # 验证图像tokens
    print(f"\n   图像tokens (第一帧的前10个):")
    img_tokens_in_input = valid_tokens[:10]
    raw_img_tokens = trajectory['tokens'][start_frame][:10]
    print(f"      处理后: {img_tokens_in_input.tolist()}")
    print(f"      原始: {raw_img_tokens.tolist()}")
    if np.array_equal(img_tokens_in_input, raw_img_tokens):
        print(f"      ✅ 图像tokens一致")
    else:
        print(f"      ❌ 图像tokens不一致")
    
    # 验证轮速tokens
    print(f"\n   轮速tokens (第一帧):")
    wheel_tokens_in_input = valid_tokens[160:162]
    raw_wheel_speeds = trajectory['wheel_speeds'][start_frame]
    
    # 重新计算轮速tokens
    wheel_speeds_clipped = np.clip(raw_wheel_speeds, WHEEL_SPEEDS_RANGE[0], WHEEL_SPEEDS_RANGE[1])
    expected_wheel_tokens = np.digitize(wheel_speeds_clipped, WHEEL_SPEED_BINS, right=True)
    
    print(f"      处理后的tokens: {wheel_tokens_in_input.tolist()}")
    print(f"      预期tokens: {expected_wheel_tokens.tolist()}")
    print(f"      原始轮速值: {raw_wheel_speeds.tolist()}")
    if np.array_equal(wheel_tokens_in_input, expected_wheel_tokens):
        print(f"      ✅ 轮速tokens一致")
    else:
        print(f"      ❌ 轮速tokens不一致")
    
    # 验证动作tokens
    if len(valid_tokens) > 162:  # 不是最后一帧
        print(f"\n   动作ID (第一帧):")
        action_in_input = valid_tokens[162]
        raw_action = trajectory['actions'][start_frame]
        print(f"      处理后: {action_in_input}")
        print(f"      原始: {raw_action}")
        if action_in_input == raw_action:
            print(f"      ✅ 动作ID一致")
        else:
            print(f"      ❌ 动作ID不一致")
    
    # 验证action_labels
    print(f"\n📋 动作标签对比:")
    print(f"   处理后的标签: {action_labels.tolist()}")
    
    expected_labels = trajectory['actions'][frame_idx:frame_idx + 16]
    print(f"   预期的标签: {expected_labels.tolist()}")
    
    if np.array_equal(action_labels[:len(expected_labels)], expected_labels):
        print(f"   ✅ 动作标签一致")
    else:
        print(f"   ❌ 动作标签不一致")
    
    # 性能统计
    print(f"\n📊 数据处理统计:")
    print(f"   原始数据总大小: {sum(raw_data[k].nbytes for k in raw_data.files) / 1024 / 1024:.2f} MB")
    print(f"   处理后样本数: {len(dataset)}")
    print(f"   每个样本token数: {len(valid_tokens)}")


def main():
    """主函数"""
    data_path = "/Users/liuchuan/canpan/FSD/training/data/trajectory_0000.npz"
    data_dir = "/Users/liuchuan/canpan/FSD/training/data"
    
    print("\n" + "="*80)
    print("🔬 数据分析和对比工具")
    print("="*80)
    
    # 1. 分析原始数据
    raw_data = analyze_raw_data(data_path)
    
    # 2. 分析处理后的数据
    dataset, sample, sample_info = analyze_processed_data(data_path, data_dir)
    
    # 3. 对比数据
    compare_data(raw_data, dataset, sample_info)
    
    print("\n" + "="*80)
    print("✅ 数据分析和对比完成")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

