# 📊 训练数据目录说明

本目录包含用于训练DSD模型的轨迹数据。

## 📁 目录结构

```
collected_data/
├── train/              # 训练集轨迹文件
│   └── trajectory_*.npz
├── val/                # 验证集轨迹文件
│   └── trajectory_*.npz
└── README.md           # 本文件
```

## 📋 数据格式

每个轨迹文件（`.npz`格式）包含以下字段：

### 必需字段

1. **`tokens`** - 图像VQ-VAE编码
   - **形状**: `(T, 160)`
   - **类型**: `np.int32` 或 `np.int64`
   - **范围**: `0-1023`
   - **含义**: 每帧图像被编码为160个tokens（VQ-VAE编码）
   - **示例**: `tokens[0]` 是第0帧的160个图像tokens

2. **`wheel_speeds`** - 轮速原始值
   - **形状**: `(T, 2)`
   - **类型**: `np.float32` 或 `np.float64`
   - **范围**: `[-150, 150]`
   - **含义**: 每帧的左右轮速度（单位：cm/s）
   - **示例**: `wheel_speeds[0] = [left_speed, right_speed]`

3. **`actions`** - 动作ID
   - **形状**: `(T,)`
   - **类型**: `np.int32` 或 `np.int64`
   - **范围**: `0-8`
   - **含义**: 每帧执行的动作ID
   - **动作映射**:
     ```
     0: W+D  (前进+右转)
     1: W    (前进)
     2: W+A  (前进+左转)
     3: D    (右转)
     4: -    (无动作/停止)
     5: A    (左转)
     6: S+D  (后退+右转)
     7: S    (后退)
     8: S+A  (后退+左转)
     ```

### 可选字段

4. **`images`** - 原始图像（可选）
   - **形状**: `(T, H, W, 3)`
   - **类型**: `np.uint8`
   - **范围**: `0-255`
   - **含义**: 原始RGB图像（用于可视化或VQ-VAE训练）
   - **注意**: 如果提供，将用于图像编码；如果不提供，将使用`tokens`

## 🔧 数据生成

### 方法1: 从Comma.ai Body收集数据

使用`bodyjim`库从Comma.ai Body收集数据：

```python
from bodyjim import BodyEnv
import numpy as np

env = BodyEnv(body_address, ["road"], ["wheelSpeeds"])
env.reset()

trajectory = {
    'tokens': [],      # 图像tokens
    'wheel_speeds': [], # 轮速
    'actions': [],     # 动作
    'images': []       # 原始图像（可选）
}

for step in range(num_steps):
    # 执行动作
    action = (x, y)  # 控制命令
    obs, reward, done, truncated, info = env.step(action)
    
    # 编码图像（使用VQ-VAE encoder）
    image = obs["cameras"]["road"]
    image_tokens = vq_vae_encoder(image)  # shape: (160,)
    
    # 获取轮速
    wheel_speeds = obs["wheelSpeeds"]  # shape: (2,)
    
    # 记录动作ID（根据action计算）
    action_id = compute_action_id(action)  # 0-8
    
    # 保存
    trajectory['tokens'].append(image_tokens)
    trajectory['wheel_speeds'].append(wheel_speeds)
    trajectory['actions'].append(action_id)
    trajectory['images'].append(image)  # 可选

# 保存为npz
np.savez(
    'trajectory_0000.npz',
    tokens=np.array(trajectory['tokens']),
    wheel_speeds=np.array(trajectory['wheel_speeds']),
    actions=np.array(trajectory['actions']),
    images=np.array(trajectory['images'])  # 可选
)
```

### 方法2: 从已有数据转换

如果你有原始视频和传感器数据，需要：

1. **图像编码**: 使用VQ-VAE encoder将图像编码为tokens
2. **轮速归一化**: 确保轮速在`[-150, 150]`范围内
3. **动作映射**: 将控制命令映射到动作ID (0-8)

## 📊 数据统计

### 当前数据集

- **训练集**: `train/trajectory_*.npz`
  - 轨迹数量: 69条
  - 总样本数: 17,309个
  - 平均轨迹长度: ~251帧

- **验证集**: `val/trajectory_*.npz`
  - 轨迹数量: 24条
  - 总样本数: 5,968个
  - 平均轨迹长度: ~249帧

### 数据质量要求

1. **轨迹长度**: 每条轨迹至少需要 `16 + context_len` 帧
   - `context_len = 2607` (对应16帧历史)
   - 未来动作数 = 16
   - **最小长度**: 至少32帧

2. **动作分布**: 建议各类动作都有一定比例
   - 避免某些动作类别完全缺失
   - 如果类别不平衡，训练时会使用Focal Loss和类别权重

3. **数据完整性**: 确保所有必需字段都存在
   - `tokens`, `wheel_speeds`, `actions` 必须存在
   - `images` 可选，但建议保留用于调试

## 🔍 数据验证

使用以下脚本验证数据格式：

```python
import numpy as np
from pathlib import Path

def validate_trajectory(traj_path):
    """验证轨迹文件格式"""
    data = np.load(traj_path)
    
    # 检查必需字段
    required = ['tokens', 'wheel_speeds', 'actions']
    for field in required:
        if field not in data:
            raise ValueError(f"缺少字段: {field}")
    
    # 检查形状
    T = len(data['actions'])
    assert data['tokens'].shape == (T, 160), f"tokens形状错误: {data['tokens'].shape}"
    assert data['wheel_speeds'].shape == (T, 2), f"wheel_speeds形状错误: {data['wheel_speeds'].shape}"
    assert data['actions'].shape == (T,), f"actions形状错误: {data['actions'].shape}"
    
    # 检查范围
    assert data['tokens'].min() >= 0 and data['tokens'].max() <= 1023, "tokens范围错误"
    assert data['wheel_speeds'].min() >= -150 and data['wheel_speeds'].max() <= 150, "wheel_speeds范围错误"
    assert data['actions'].min() >= 0 and data['actions'].max() <= 8, "actions范围错误"
    
    print(f"✅ {traj_path.name}: 验证通过 (T={T})")

# 验证所有轨迹
for traj_file in Path('train').glob('*.npz'):
    validate_trajectory(traj_file)
```

## 📈 数据使用

训练脚本会自动加载数据：

```python
from training.data.dataset import RoamTrajectoryDataset

# 创建数据集
dataset = RoamTrajectoryDataset(
    data_dir='collected_data',
    context_len=2607,
    num_future_actions=16,
    split='train'
)

# 获取样本
sample = dataset[0]
# sample包含:
#   - input_ids: (2607,) 输入序列
#   - action_labels: (16,) 未来16步动作标签
#   - attention_mask: (2607,) 注意力掩码
```

## 🚨 常见问题

### Q1: 数据文件太大怎么办？

**A**: 如果数据文件很大，可以考虑：
- 使用数据压缩（`.npz`已经压缩）
- 分批保存（每个文件包含多条短轨迹）
- 使用HDF5格式（`h5py`）替代npz

### Q2: 如何增加数据量？

**A**: 
1. 收集更多轨迹（使用`bodyjim`）
2. 数据增强（图像翻转、旋转等）
3. 合成数据（如果适用）

### Q3: 动作分布不平衡怎么办？

**A**: 训练脚本会自动：
- 计算类别权重
- 使用Focal Loss处理不平衡
- 可选：使用平衡采样（`--balanced-sampling`）

### Q4: 如何检查数据质量？

**A**: 使用数据分析脚本：

```bash
cd training
python data_analysis_and_comparison.py ../collected_data/train/trajectory_0000.npz
```

## 📚 相关文档

- [数据集加载代码](../training/data/dataset.py) - 数据加载实现
- [数据验证报告](../training/data/docs/1_✅_dataset.py数据拼接验证报告.md) - 数据格式验证
- [训练脚本](../training/train_optimized_mpc.py) - 训练时如何使用数据

---

**最后更新**: 2025-11-09  
**维护者**: DSD项目团队

