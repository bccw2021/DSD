# GPT-2 × ACT 计划器整合笔记

> 汇总 GPT-2 行为规划模型与 ALOHA ACT 技术之间的关系、差异、实现要点，方便后续查阅。

---

## 1. 数据与表示

- **历史输入**（离散 token）
  - 16 帧视觉与动力学历史（t-15 ~ t）。
  - 每帧：160 图像 token（0–1023）+ 2 轮速 token（0–511）+ 1 动作 token（0–8）。
  - 最后一帧不含动作 token，表示当前状态。
  - 参考：`CommaAIGPT2Model.forward` @training/models/gpt2_commaai_style.py#204-249。

- **GPT-2 hidden_states**
  - Transformer 最后一层输出的连续浮点表示（memory）。
  - 用于语言模型头（LM Head）和计划头（Plan Head）。

---

## 2. GPT-2 计划头（当前版本）

- **PlanHead 结构**：两层 LN+MLP 残差 + Linear 输出 144 维 logits，可 reshape 为 16×9 动作分类概率。
- **训练损失**（现状）
  - CrossEntropy / Focal Loss 等离散分类损失在 `compute_loss` 中实现 @training/train_commaai_style.py#463-489。
- **局限**
  - 输出为离散动作 logits，缺少潜变量与多样性控制；无法直接应用 ACT 的 L1+KL 结构。

---

## 3. ACT 核心设计（参考实现）

- **Plan Head = Transformer 解码器**
  - 输入：多摄像头图像特征、本体状态、learnable queries。
  - 产出：`action_head` 输出连续动作序列，`is_pad_head` 预测有效长度。
  - 参考：`DETRVAE.forward` @aloha/act/detr/models/detr_vae.py#34-139、Transformer 解码流程 @aloha/act/detr/models/transformer.py#49-141。

- **潜变量（CVAE）**
  - 将真实动作序列编码成 `(μ, logσ²)`，通过重参数化采样 `z = μ + σ·ε`。
  - KL 正则约束后验接近标准正态，推理时可从先验采样生成多样计划。
  - 参考：`latent_proj`、`kl_divergence` 计算 @aloha/act/detr/models/detr_vae.py#87-114、@aloha/act/policy.py#27-64。

- **训练损失**
  - 主要组成：L1 重建（掩码无效时间步）+ KL 正则；CNN 基线使用 MSE @aloha/act/policy.py#71-99。

---

## 4. GPT-2 引入 ACT 技术的步骤

1. **多 Query 解码结构**
   - 将 `hidden_states`（连续 memory）接入 Transformer decoder：learnable queries 表示 16 个未来时间步。
   - Cross-attention：每个 query 与 memory 交互，生成对应时间步动作表征。

2. **潜变量模块**
   - 新增 `latent_proj`，根据 hidden_states + 真实动作生成 μ/logσ²。
   - 重参数化采样 z → 与 decoder/queries 融合。
   - 推理时从 `N(0, I)` 采样，提升多样性。

3. **损失调整**
   - 若动作数据可转为连续（真实控制量或 one-hot 概率），使用 L1/MSE 重建；
   - 叠加 KL 项：`KL = 0.5 * mean(-1 - logσ² + μ² + exp(logσ²))`。
   - 可保留 LM Loss 作为辅助，组合权重：`total = lm_weight*LM + plan_weight*L1 + kl_weight*KL`。

4. **训练管线修改**
   - `forward` 返回 `plan`, `mu`, `logvar` 以便损失函数访问；
   - `compute_loss` 中按 ACT 方式处理掩码、采样和 KL。

---

## 5. 形象类比

| 角色 | GPT-2 模型 | ACT 模型 | 类比 |
| --- | --- | --- | --- |
| memory | `hidden_states` | 编码器输出 | 历史百科书 |
| learnable queries | 待引入 | `self.query_embed` | 16 个“问题模板” |
| cross-attention | PlanHead 增强版 | 解码器 | 拿问题去百科找答案 |
| `latent_proj` | 待引入 | 现有模块 | 把行动总结成“地图中心+范围” |
| 重参数化 | 待引入 | 现有模块 | 在地图中心附近抖动取样 |
| KL 正则 | 待引入 | 现有模块 | 保证地图分布均匀，不塌缩 |

---

## 6. 实施建议

1. **先改 Plan Head**：构建 learnable queries + decoder，仍输出 16×动作维度。
2. **再加潜变量**：利用真实动作编码 μ/logσ²，加入重参数化与 KL。
3. **确定训练目标**：准备连续目标（真实控制量或 soft label），替换 CrossEntropy。
4. **调参与验证**：关注 KL 权重、plan_weight，观察计划多样性与准确率。

---

## 7. 关键代码索引

- GPT-2 主体与 Plan Head：@training/models/gpt2_commaai_style.py#22-249
- 训练损失（CrossEntropy/Focal）：@training/train_commaai_style.py#463-489
- ACT Policy（L1+KL/MSE）：@aloha/act/policy.py#9-103
- DETR-VAE Plan Head + 潜变量：@aloha/act/detr/models/detr_vae.py#34-139
- Transformer 解码器实现：@aloha/act/detr/models/transformer.py#20-141

---

如需继续扩展，可在此基础上补充具体实现或实验记录。
