# OpenEMMA 架构逐层拆解

## 1. 总览

OpenEMMA 把自动驾驶规划表述为视觉问答：

$$
P_{t+1:t+T}=F_{kin}\left(
F_{parse}\left(
F_{VLM}(I_t,H_t,R_t)
\right)\right),
$$

其中 $I_t$ 是前视图，$H_t$ 是历史自车状态，$R_t$ 是通过提示词得到的可解释 rationale，`parse` 把文本变为控制量，$F_{kin}$ 做运动学积分。

## 2. Stage 1：推理

论文将推理拆成三个可读部分：

1. **Scene Description**：交通灯、车道、道路结构与参与者；
2. **Major Objects**：最影响自车的 2–3 个对象、位置、运动和风险；
3. **Intent Command**：左/右/直行与加速/匀速/减速/停车。

记三段结果为

$$
R_t=(r_t^{scene},r_t^{object},r_t^{intent}).
$$

它们不是检测或控制的数值真值，而是上下文扩展。论文的 zero-shot baseline 去掉 $R_t$，只用图像和历史状态生成未来控制，以此比较 CoT 的作用。

## 3. Stage 2：控制预测

第二阶段把 $R_t$ 与历史控制拼入提示词，输出：

$$
U_{t+1:t+T}={(v_i,\kappa_i)\}_{i=1}^{T}.
$$

速度和曲率比直接输出世界坐标更可解释，也更接近驾驶员的油门/转向概念。它们不是车辆底层执行器指令；真正控制还需车辆动力学、约束和闭环控制器。

## 4. 文本解析器是模型接口

VLM 输出是字符串。上游用正则表达式寻找 `[number, number]`。因此以下都属于系统失败：

- 数量少于 10；
- 使用圆括号或表格；
- 输出 `nan`、单位文字或科学计数法而解析器不支持；
- 拒答或道歉；
- 曲率忘记除以 100。

本仓库使用贪心解码、严格数量检查、有限范围裁剪，并同时保存原始字符串。裁剪不是让错误预测变正确，而是防止异常文本导致后续绘图和积分溢出。

## 5. 运动学层

解析后的控制经过

```text
[speed, curvature]
        ↓ theta' = curvature × speed
heading sequence
        ↓ x' = speed × cos(theta), y' = speed × sin(theta)
future trajectory
```

这部分没有可学习参数，完整推导见 [公式](04_math.md)。

## 6. 视觉专家

论文指出通用 MLLM 的精确空间检测较弱，因此使用：

1. 经 nuImages 微调的 YOLO11n 预测 2D 框；
2. 对每个裁剪目标，ResNet18 回归尺寸、局部朝向 bin 与置信度；
3. 结合 2D 框、相机内参、类别平均尺寸和几何一致性求 3D 位置；
4. 投影 3D 框回图像。

视觉专家与规划提示词在固定上游实现中并未形成强数值耦合：GPT 可视化路径会调用它，本地 Qwen 规划路径不会把 3D 框写回提示词。本仓库分别验证两条路径，并明确这个边界。

## 7. 推理与训练

OpenEMMA 论文的 VLM 规划实验是预训练 MLLM 的 zero-shot/CoT 推理，没有对 Qwen、LLaVA 或 Llama 做驾驶微调。论文真正训练的是 YOLO11n 视觉专家。若进一步做 VLM LoRA，属于合理扩展而不是论文复现，详见 [训练教学](05_training_guide.md)。

下一步：[公式推导](04_math.md)。

