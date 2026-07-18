# OpenEMMA 训练全流程教学

> 本章区分“论文真正训练了什么”和“如果继续研究可以怎样训练”。本仓库没有执行完整训练。

## 1. 先纠正一个常见误解

OpenEMMA 的轨迹规划实验没有微调 Qwen2-VL、LLaVA、Llama 或 GPT-4o。论文把预训练 MLLM 用作：

- zero-shot baseline：图像 + 历史状态直接生成未来控制；
- OpenEMMA：先生成 CoT rationale，再生成未来控制。

论文的效率主张正是尽量利用 inference-time reasoning，避免昂贵的驾驶 VLM fine-tuning。因此不能把下载 Qwen 权重和运行提示词称作“训练 OpenEMMA”。

论文中实际训练的是视觉专家的 **YOLO11n 2D 检测器**；YOLO3D 的 3D 回归网络沿用已有权重。

## 2. 论文 YOLO11n 训练协议

论文第 3.2 节给出：

| 项目 | 论文设置 |
|---|---|
| 数据 | nuImages |
| 输入尺寸 | 640 × 360 |
| 初始化 | Ultralytics COCO 预训练权重 |
| GPU | 单张 RTX 4060 Ti |
| Epoch | 300 |
| Batch size | 50 |
| 优化器 | SGD |
| 初始学习率 | 0.01 |
| 最终学习率 | 0.0001，线性下降 |
| Momentum | 0.937 |
| Weight decay | 0.0005 |
| 最佳 checkpoint | epoch 290 |
| 最佳 mAP50 | 0.60316 |

训练目标是标准 YOLO 检测损失的组合，可概括为：

$$
\mathcal L_{2D}=\lambda_{box}\mathcal L_{box}
+\lambda_{cls}\mathcal L_{cls}
+\lambda_{dfl}\mathcal L_{DFL}.
$$

具体损失实现与默认增广会随 Ultralytics 版本变化。若要严格重训，必须固定与权重一致的上游版本，而不是只抄论文超参数后使用任意新版 `ultralytics`。

## 3. YOLO11n 训练流程

以下是教学流程，未在本仓库执行：

1. 下载 nuImages 原始图像与标注；
2. 把类别映射成 Ultralytics YOLO 格式；
3. 按官方 train/val split，禁止同一图像重复进入两边；
4. 将图像缩放/letterbox 到 640 × 360 对应设置；
5. 加载 COCO `yolo11n.pt`；
6. 用论文 SGD 参数训练 300 epoch；
7. 每个 epoch 在 val 上计算 precision、recall、mAP50 与 mAP50-95；
8. 保留 best 与 last，并记录数据、代码和配置哈希；
9. 用 OpenEMMA 的前视图检查类别映射和 3D 下游兼容性。

示意命令：

```bash
yolo detect train \
  model=yolo11n.pt \
  data=configs/nuimages.yaml \
  imgsz=640 \
  epochs=300 \
  batch=50 \
  optimizer=SGD \
  lr0=0.01 \
  lrf=0.01 \
  momentum=0.937 \
  weight_decay=0.0005 \
  device=0
```

`imgsz=640` 默认保持长宽比并 padding，不一定等价于论文所说直接下采样为 640×360。严格复现需检查实际 tensor shape 和上游训练脚本，这也是论文文字无法替代展开配置的例子。

## 4. YOLO3D 回归器学什么

对 2D 框裁剪特征 $f$，3D 回归器输出：

- 尺寸残差 $\Delta d=(\Delta h,\Delta w,\Delta l)$；
- 离散朝向 bin 置信度 $c_b$；
- 每个 bin 内的二维方向向量 $(\cos\delta,\sin\delta)$。

尺寸：

$$
\hat d=\bar d_{class}+\Delta d,
\qquad
\mathcal L_{dim}=\|\Delta\hat d-\Delta d^*\|_2^2.
$$

方向 bin 分类：

$$
\mathcal L_{conf}=-\log p(b^*).
$$

上游 `OrientationLoss` 对真值 bin 中的单位向量使用余弦误差：

$$
\mathcal L_{orient}=-\cos(\hat\delta-\delta^*).
$$

总损失通常写成

$$
\mathcal L_{3D}=\mathcal L_{dim}+\mathcal L_{conf}
+w\mathcal L_{orient}.
$$

随后用 2D 框紧包围 3D 框的几何约束求 3D 中心，不是网络直接回归全部七自由度。

## 5. 教学扩展：VLM SFT 数据

如果要让 Qwen 更稳定地输出驾驶控制，可构造：

$$
D=\{(I_t,H_t,R_t,U^*_{t+1:t+T})\}.
$$

- $I_t$：当前图像或多帧图像；
- $H_t$：历史速度/曲率；
- $R_t$：人工审核的场景、对象和意图 rationale；
- $U^*$：由未来 ego pose 计算的速度/曲率标签。

运行：

```powershell
conda run -n openemma-study python scripts\export_sft_sample.py
```

会生成 [`demo/openemma_sft_sample.jsonl`](../demo/openemma_sft_sample.jsonl)。它只有控制真值，没有 rationale 真值。不能用未来轨迹自动生成“看似合理的 CoT”后又声称它是人类解释；rationale 需要人工标注、教师模型生成后人工审核，或明确标注为 synthetic rationale。

### 划分规则

必须按 scene 划分。若从同一 40 帧 scene 滑出多个重叠窗口再随机拆行，train 和 val 会共享几乎相同的图像和运动，形成严重泄漏。

### 数据质检

- 图像路径可打开；
- token、时间戳和 scene 一致；
- 历史/未来各 10 个点；
- 单位固定为 m/s 与 m$^{-1}$；
- 曲率符号经过可视化检查；
- 停车、直行、左右转和异常样本都有覆盖；
- rationale 不包含未来真值泄漏；
- 输出格式恰好 10 对数值。

## 6. 自回归 SFT 损失

把目标 rationale 和控制串序列化为 token $y_{1:N}$，只对 assistant 区域计算：

$$
\mathcal L_{token}
=-\frac{1}{\sum_i m_i}
\sum_{i=1}^{N}m_i\log p_\theta(y_i\mid y_{<i},I,H),
$$

其中 $m_i=0$ 屏蔽 system/user token，$m_i=1$ 监督 assistant token。若把 prompt token 也计入 loss，模型会主要学习复述输入，而不是生成控制。

文本 CE 并不知道 `3.00` 与 `3.01` 比 `30.0` 更接近。若需要数值一致性，可增加结构化控制头或可微数值编码。

## 7. 控制与轨迹辅助损失

假设模型产生可微控制 $\hat v_i,\hat\kappa_i$：

$$
\mathcal L_{ctrl}=\frac1T\sum_i
\left(|\hat v_i-v_i^*|+\lambda_\kappa
|\hat\kappa_i-\kappa_i^*|\right).
$$

用公式 (1)–(3) 展开轨迹，可加：

$$
\mathcal L_{traj}=\frac1T\sum_i
\gamma_i\|\hat p_i-p_i^*\|_1,
$$

远期误差通常累积更大，可用 $\gamma_i$ 调节。平滑项：

$$
\mathcal L_{smooth}=\frac1{T-1}\sum_{i=2}^{T}
\left(|\hat v_i-\hat v_{i-1}|
+\lambda_s|\hat\kappa_i-\hat\kappa_{i-1}|\right).
$$

总目标示例：

$$
\mathcal L=\mathcal L_{token}
+\alpha\mathcal L_{ctrl}
+\beta\mathcal L_{traj}
+\eta\mathcal L_{smooth}.
$$

这属于研究扩展，不是 OpenEMMA 论文原损失。

## 8. LoRA 与 QLoRA

对冻结权重 $W\in\mathbb R^{d_{out}\times d_{in}}$，LoRA 学习低秩增量：

$$
W'=W+\frac{\alpha}{r}BA,
$$

其中 $A\in\mathbb R^{r\times d_{in}}$、$B\in\mathbb R^{d_{out}\times r}$，$r\ll d$。训练参数从 $d_{out}d_{in}$ 降到 $r(d_{out}+d_{in})$。

QLoRA 再把冻结基座量化为 4 bit，以降低显存；LoRA 参数和优化器状态仍用更高精度。建议顺序：

1. 先用 16–64 个样本 overfit，确认 loss 能下降且格式正确；
2. 再做单 scene 外推；
3. 最后才扩大数据和 epoch；
4. 每次保存 adapter、processor、prompt 模板和基座 revision；
5. 合并权重前先保留未合并 adapter。

## 9. 训练启动示意

下面只是完整教学形态，不应在 mini 上宣称训练出有效驾驶模型：

```bash
torchrun --nproc_per_node=2 train_openemma_sft.py \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --train-jsonl data/openemma_train.jsonl \
  --val-jsonl data/openemma_val.jsonl \
  --bf16 \
  --lora-r 16 \
  --lora-alpha 32 \
  --gradient-checkpointing \
  --per-device-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --learning-rate 2e-5 \
  --epochs 3 \
  --output-dir work_dirs/qwen2vl_openemma_lora
```

仓库没有伪造 `train_openemma_sft.py`：一个可信训练器还需明确图像 collator、assistant mask、数值辅助头、分布式保存和恢复语义。章节提供的是设计合同，而不是未验收的万能命令。

## 10. 恢复与评估

要区分：

- **初始化/微调**：只加载 base 或 adapter 权重，优化器从头开始；
- **中断续训**：恢复模型、adapter、优化器、scheduler、scaler、epoch、global step 和 sampler 状态。

评估至少包括：

- 格式成功率；
- 1/2/3/5 s ADE 与 5 s FDE；
- 速度/曲率 MAE；
- failure rate，例如 1 s L2 是否超过论文阈值；
- 按直行、转弯、停车、夜间、遮挡分层；
- 碰撞、可行驶区域和舒适性指标；
- 生成时延、峰值显存和 token 数。

只优化 open-loop ADE 不能证明闭环安全。模型可能在平均轨迹上得分较好，却忽略稀有危险对象或生成不可执行的急转控制。

## 11. 实验记录合同

每次训练至少保存：

- 数据清单和 split 哈希；
- 图像预处理与 prompt 模板；
- base model ID/revision 与许可；
- adapter 配置、展开训练参数和随机种子；
- PyTorch/Transformers/CUDA 版本；
- GPU 数、全局 batch、梯度累积和学习率；
- best/last checkpoint 哈希；
- 原始生成、解析失败样本和分层指标。

下一步：[易错点](06_troubleshooting.md)。

