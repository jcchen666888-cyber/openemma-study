# OpenEMMA 详细自测

先独立作答，再展开答案。自测分为概念、手算、代码、训练和真实复现五层。

## A. 概念题

1. OpenEMMA 为什么可以称为端到端，又为什么不是单一神经网络？
2. Stage 1 rationale 包含哪三部分？
3. Stage 2 为什么输出速度/曲率而不是直接输出世界坐标？
4. Qwen 本地路径实际使用 10 张历史图像吗？
5. 视觉专家的 2D 与 3D 部分分别由什么模型完成？
6. 文本成功生成为什么不等于规划成功？
7. 未来真值能否进入推理 prompt？
8. 论文是否微调了三个开源 VLM？
9. 本仓库为何不能和论文表 1 直接比较？
10. 一张平滑轨迹图能证明闭环安全吗？

<details><summary>答案</summary>

1. 输入最终映射到未来运动，但中间包含多次 VLM 调用、字符串解析、确定性积分和独立视觉专家，不是一个连续可微网络。
2. Scene description、major/critical objects、intent command。
3. 控制量更可解释，并可通过运动学积分统一生成轨迹；代价是文本数值与车辆动力学仍可能不可靠。
4. 否。固定上游本地分支在生成前把输入替换为当前 `CAM_FRONT` 图像；历史只有数值状态。
5. nuImages 微调的 YOLO11n 做 2D；ResNet18 回归尺寸/方向，再用几何一致性求 3D 位置。
6. 还可能数量不足、单位错误、曲率未反缩放、数值越界、轨迹误差大或不安全。
7. 不能；它只用于评估或训练标签。
8. 没有。论文使用预训练 MLLM 做 zero-shot/CoT 推理；训练的是 YOLO11n。
9. 这里只跑 mini 的一个窗口和一个模型；论文使用完整 val 的 150 scenes 和不同实现协议。
10. 不能。积分天然平滑，仍可能碰撞、越界、误判意图或在长尾场景失败。

</details>

## B. 手算题

### B1. 直线积分

$v=2$ m/s、$\kappa=0$、$\Delta t=0.5$ s，共 4 步，初始 $(0,0,0)$。终点？

<details><summary>答案</summary>

每步前进 1 m，终点 $(4,0)$，航向 0。

</details>

### B2. 航向变化

$v=2$ m/s、$\kappa=0.1$ m$^{-1}$、持续 5 s。半径和总航向变化？

<details><summary>答案</summary>

$R=1/\kappa=10$ m，$\Delta\theta=\kappa vT=1$ rad。

</details>

### B3. 曲率缩放

模型输出 `[8.0, -2.5]`，协议第二项为 `curvature × 100`。真实控制？

<details><summary>答案</summary>

速度 8.0 m/s，曲率 $-0.025$ m$^{-1}$。

</details>

### B4. 时间索引

关键帧名义间隔 0.5 s。1/2/3 s ADE 分别取多少点？

<details><summary>答案</summary>

2、4、6 个未来点，且预测与真值必须同索引。

</details>

### B5. ADE

两点真值为 $(1,0),(2,0)$，预测为 $(1,1),(2,2)$。1 s ADE？

<details><summary>答案</summary>

距离为 1 和 2，平均 1.5 m。

</details>

### B6. LoRA 参数量

$W$ 为 $4096\times4096$，LoRA rank $r=16$。原参数量和 LoRA 两矩阵参数量？

<details><summary>答案</summary>

原矩阵 $16,777,216$；LoRA 为 $16(4096+4096)=131,072$，约为 0.78%。

</details>

### B7. 训练目标

为什么只用 token CE 可能把 `3.01` 和 `30.1` 看成同等严重或不稳定的字符串错误？

<details><summary>答案</summary>

CE 优化 token 概率，没有显式数值距离。需要一致数字格式，或增加结构化控制/轨迹损失。

</details>

## C. 代码自测

### C1. Python 语法

```powershell
$envRoot = (conda env list --json | ConvertFrom-Json).envs |
  Where-Object { (Split-Path $_ -Leaf) -eq 'openemma-study' } |
  Select-Object -First 1
$python = Join-Path $envRoot 'python.exe'
& $python -m py_compile `
  demo\minimal_openemma_loop.py `
  scripts\download_model.py `
  scripts\export_sft_sample.py `
  scripts\run_openemma_mini.py `
  scripts\run_yolo3d_sample.py `
  scripts\verify_setup.py
```

### C2. 数学闭环

```powershell
& $python demo\minimal_openemma_loop.py --self-test --no-show
```

预期：

```text
PASS: 5/5 mathematical and closed-loop self-tests
```

### C3. PowerShell 语法

```powershell
Get-ChildItem scripts -Filter *.ps1 | ForEach-Object {
  $tokens=$null; $errors=$null
  [System.Management.Automation.Language.Parser]::ParseFile(
    $_.FullName,[ref]$tokens,[ref]$errors) > $null
  if ($errors) { throw "$($_.Name): $errors" }
}
```

### C4. 数据与模型

```powershell
& $python scripts\verify_setup.py
```

预期末行：`PASS: dataset, pinned model snapshot, and CUDA runtime are ready`。

### C5. SFT 样本

```powershell
& $python scripts\export_sft_sample.py
```

检查 JSONL 恰好一行、目标恰好 10 对、图片路径相对数据根目录、metadata 明确 rationale 不是真值。

## D. 训练判断题

1. OpenEMMA 的 Qwen 结果来自驾驶 SFT。
2. mini 上 overfit 一个窗口可以验证训练代码路径。
3. mini 上 loss 下降可以证明驾驶泛化。
4. YOLO11n 的 COCO 权重等于论文最终检测权重。
5. `load adapter` 等于恢复完整训练。
6. 按窗口随机拆分 train/val 是合理做法。
7. QLoRA 会量化冻结基座，但 LoRA 参数仍可训练。

<details><summary>答案</summary>

1. 错；是预训练 Qwen 的推理。
2. 对，只能验证 forward/backward/optimizer/save。
3. 错。
4. 错；论文在 nuImages 上继续训练 300 epoch。
5. 错；完整恢复还需优化器、调度器和 step 等状态。
6. 错；重叠 scene 会泄漏。
7. 对。

</details>

## E. 真实复现验收

- [ ] OpenEMMA 与 Qwen revision 已固定；
- [ ] 10 / 404 / 31,206 数据基数通过；
- [ ] 20 个 token 同 scene、时间戳递增；
- [ ] 5 个模型 shard 和总字节数通过；
- [ ] BF16 CUDA 矩阵乘通过；
- [ ] YOLO11n 与 YOLO3D 输出图片和 JSON；
- [ ] 三段 rationale 与一段控制生成全部保存；
- [ ] 控制可解析出 10 对有限数；
- [ ] 积分产生 10 个轨迹点；
- [ ] 1/2/3/5 s ADE 与 5 s FDE 有限；
- [ ] 相机投影、世界轨迹和控制曲线同时可视化；
- [ ] 轻量自测 5/5；
- [ ] 能解释为什么该结果不等于论文指标或安全证明。

## F. 进阶思考

1. CoT 可能帮助规划，也可能把第一阶段的幻觉传播到第二阶段。怎样做消融？
2. 如何同时评估 rationale 的真实性和轨迹性能，而不奖励“听起来合理”的虚构解释？
3. 固定 $\Delta t=0.5$ 与使用真实时间戳分别有什么利弊？
4. 如何设计 constrained decoding，使格式 100% 可解析又不限制合理速度范围？
5. 如果用 10 张历史图像替代当前单图，视觉 token、显存和时延怎样变化？
6. 如何把 YOLO3D 数值框真正反馈进规划提示或结构化 cross-attention，而不只是画图？

理想回答应给出假设、控制变量、指标、失败样本和可复现实验协议。
