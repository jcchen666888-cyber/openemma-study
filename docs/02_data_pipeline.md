# OpenEMMA 数据流水线

## 1. 一条输入由什么组成

对当前关键帧 $t$，本仓库构造：

$$
X_t=\left(I_t,\{v_{t-9:t},\kappa_{t-9:t}\}\right),
$$

其中 $I_t$ 是 `CAM_FRONT` 图像，$v$ 是自车速度，$\kappa$ 是平面曲率。未来 10 个关键帧的 ego pose 只用于评估，不进入模型提示词。

上游提示词称“过去 5 秒的 10 帧图像”，但 Qwen/LLaVA 本地分支在进入生成函数前把 `obs_images` 覆盖为 `curr_image`，实际只传当前前视图。本仓库明确记录真实模态，不让提示词与张量输入互相矛盾。

## 2. nuScenes token 链

从 `scene.first_sample_token` 开始沿 `sample.next` 遍历：

```text
scene
  └─ sample(t)
       ├─ data['CAM_FRONT'] → sample_data
       ├─ sample_data.ego_pose_token → ego_pose
       └─ sample_data.calibrated_sensor_token → camera calibration
```

`sample.timestamp` 的单位是微秒。mini 关键帧名义频率是 2 Hz，但真实间隔存在约 0.40/0.60 s 的抖动；`scene-0103` 的中位间隔仍接近 0.5 s。本文按论文协议使用固定 $\Delta t=0.5$ s，所以窗口名义长度为：

- 10 个历史点：5 s；
- 10 个未来点：5 s；
- 总共 20 个连续 sample。

不能随机取 20 张图片：速度、曲率、真值轨迹、相机外参和 scene 边界都依赖 token 链。

## 3. 从位置到速度

给定世界坐标位置 $p_i=(x_i,y_i)$ 和 $\Delta t=0.5$ s：

$$
v_i=\frac{\|p_i-p_{i-1}\|_2}{\Delta t}.
$$

上游代码直接使用位置差范数，没有除以 $\Delta t$，数值单位更接近“米/关键帧”。本仓库使用 m/s，并在提示词中写明单位。

## 4. 从三点估计离散曲率

相邻三点构成三角形。设边长

$$
a=\|p_i-p_{i-1}\|,\quad
b=\|p_{i+1}-p_i\|,\quad
c=\|p_{i+1}-p_{i-1}\|,
$$

有向叉积为

$$
z=(p_i-p_{i-1})\times(p_{i+1}-p_{i-1}).
$$

因为三角形面积 $A=|z|/2$、外接圆曲率 $1/R=4A/(abc)$，带符号曲率为

$$
\kappa_i=\frac{2z}{abc}.
$$

正号代表左转，负号代表右转。直线或重复点的分母接近零时设为 0。

## 5. 为什么提示词用 `curvature × 100`

道路曲率常只有 $10^{-3}$ 到 $10^{-1}\,\mathrm{m}^{-1}$。上游先乘 100 再格式化为一位小数，降低文本中小数被舍入为零的概率：

$$
c_i=100\kappa_i.
$$

模型输出解析后必须除以 100。忘记反缩放会让航向变化放大 100 倍。

## 6. 监督与泄漏

未来位置 $p^*_{t+1:t+10}$ 只用于：

- 计算 ADE/FDE；
- 绘制绿色真值轨迹；
- 教学训练章节中的标签构造。

推理提示中不能出现未来位置、未来速度、未来 command 或 scene 描述真值。若做训练，应按 scene 划分 train/val，不能把同一 scene 的相邻窗口分到两侧，否则视觉和轨迹高度重叠，指标会虚高。

下一步：[架构](03_architecture.md)。
