import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms

from detr.main import build_ACT_model_and_optimizer, build_CNNMLP_model_and_optimizer
import IPython
e = IPython.embed

class ACTPolicy(nn.Module):
    """基于 DETR-VAE 的 ACT 策略封装模块。

    功能：
      1. 根据传入的 `args_override` 构建 ACT 模型与优化器。
      2. 训练阶段计算 CVAE 的重建损失与 KL 正则，实现行为克隆 + 潜变量约束。
      3. 推理阶段在无动作标签时，从先验分布采样未来动作计划，实现多步控制。"""

    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        # Core CVAE-based ACT model (see detr/models/detr_vae.py)
        self.model = model
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        print(f'KL Weight {self.kl_weight}')

    def __call__(self, qpos, image, actions=None, is_pad=None):
        """执行一次前向传播。

        参数：
            qpos: 机器人关节角 (batch, nqpos)。
            image: 多摄像头图像张量 (batch, cams, C, H, W)。
            actions: 训练时的真实动作序列；推理时为 ``None``。
            is_pad: True 表示该时间步为 padding，不计入损失。

        数学说明：
            - 图像归一化：对输入像素执行 \(x' = (x - \mu)/\sigma\)，保持与 ImageNet 统计一致。
            - 重建损失：\(\mathcal{L}_{\text{L1}} = \frac{1}{N} \sum_{i,t}(1 - m_{i,t}) \lVert a_{i,t} - \hat{a}_{i,t} \rVert_1\)。
            - KL 损失：\(\mathcal{L}_{\text{KL}} = D_{KL}(q(z|x,a) \parallel \mathcal{N}(0, I))\)，约束潜变量贴近标准正态。
            - 总损失：\(\mathcal{L} = \mathcal{L}_{\text{L1}} + \lambda_{KL} \mathcal{L}_{\text{KL}}\)，其中 \(\lambda_{KL} = \text{kl_weight}\)。"""

        env_state = None  # 当前实现未显式建模环境状态，可在此扩展
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        # 对图像执行通道标准化，使其符合预训练骨干的输入分布
        image = normalize(image)
        if actions is not None:  # training time branch
            # Keep only the horizon length expected by the decoder (num_queries)
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad)
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            # 通过 (1 - padding) 掩码仅统计有效时间步的重建误差
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            # 总损失 = L1 重建 + KL 正则（权重为 kl_weight）
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight
            return loss_dict
        else:  # inference time branch
            # 推理阶段：无动作标签，CVAE 解码器从先验 \mathcal{N}(0,I) 采样潜变量
            a_hat, _, (_, _) = self.model(qpos, image, env_state)
            return a_hat

    def configure_optimizers(self):
        return self.optimizer


class CNNMLPPolicy(nn.Module):
    """基线策略：使用 CNN + MLP 直接回归动作，用于与 CVAE 版本对比。"""

    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_CNNMLP_model_and_optimizer(args_override)
        self.model = model  # Deterministic decoder
        self.optimizer = optimizer

    def __call__(self, qpos, image, actions=None, is_pad=None):
        env_state = None  # 占位：可扩展加入环境状态
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None:  # training time branch
            actions = actions[:, 0]
            a_hat = self.model(qpos, image, env_state, actions)
            mse = F.mse_loss(actions, a_hat)
            loss_dict = dict()
            loss_dict['mse'] = mse
            loss_dict['loss'] = loss_dict['mse']
            return loss_dict
        else:  # inference time
            # 推理阶段直接输出回归结果（单步动作）
            a_hat = self.model(qpos, image, env_state)
            return a_hat

    def configure_optimizers(self):
        """返回训练时使用的优化器。"""
        return self.optimizer


def kl_divergence(mu, logvar):
    """计算对角高斯后验与标准正态先验的 KL 散度。

    数学推导：
        设后验分布 \(q(z|x,a) = \mathcal{N}(\mu, \operatorname{diag}(\exp(\log \sigma^2)))\)，
        则单样本 KL 为：
        \[
            D_{KL}(q \parallel p) = -\tfrac{1}{2} \sum_j \big(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\big)
        \]
        代码实现中 `logvar` = \(\log \sigma^2\)，故对应于上式中的 \(\log \sigma_j^2\)。"""
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld
