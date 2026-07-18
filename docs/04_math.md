# OpenEMMA 公式推导

## 1. 从曲率到航向

平面轨迹弧长记为 $s$，航向为 $\theta$。曲率定义：

$$
\kappa=\frac{d\theta}{ds}.
$$

又因为速度 $v=ds/dt$，由链式法则：

$$
\frac{d\theta}{dt}=\frac{d\theta}{ds}\frac{ds}{dt}=\kappa v.
$$

因此连续时间航向为

$$
\theta(t)=\theta_0+\int_0^t \kappa(\tau)v(\tau)d\tau.
$$

采样周期 $\Delta t=0.5$ s、每段控制为常数时：

$$
\theta_i=\theta_{i-1}+\kappa_i v_i\Delta t. \tag{1}
$$

## 2. 从航向到位置

速度分解：

$$
\dot x=v\cos\theta,\qquad
\dot y=v\sin\theta. \tag{2}
$$

最简单前向 Euler 使用段起点航向；本仓库采用中点航向降低转弯段误差：

$$
\bar\theta_i=\theta_{i-1}+\frac12\kappa_i v_i\Delta t,
$$

$$
x_i=x_{i-1}+v_i\cos\bar\theta_i\Delta t,
$$

$$
y_i=y_{i-1}+v_i\sin\bar\theta_i\Delta t. \tag{3}
$$

当 $\kappa=0$ 时，航向不变并沿直线前进；当 $v=0$ 时，位置和航向都不应变化。教学 Demo 用这两个退化情形做单元测试。

## 3. 常曲率的几何检查

若 $v,\kappa$ 恒定且 $\kappa\ne0$，轨迹是半径

$$
R=\frac{1}{|\kappa|}
$$

的圆弧，总航向变化

$$
\Delta\theta=\kappa vT.
$$

例如 $v=2$ m/s、$\kappa=0.1$ m$^{-1}$、$T=5$ s，则 $R=10$ m、$\Delta\theta=1$ rad。这是自测题和数值实现的量纲检查。

## 4. 三点曲率推导

三点 $p_{i-1},p_i,p_{i+1}$ 的外接圆满足

$$
R=\frac{abc}{4A}.
$$

二维有向叉积 $z=(p_i-p_{i-1})\times(p_{i+1}-p_{i-1})=2A_s$，于是

$$
\kappa_i=\frac{1}{R}\operatorname{sign}(A_s)
=\frac{2z}{abc}. \tag{4}
$$

`cross > 0` 代表从第一条边逆时针转向第二条边。在本仓库世界坐标约定下记为正曲率；若换到图像坐标，y 轴向下会翻转符号，不能混用。

## 5. 世界点投到相机

nuScenes 给出相机到自车变换 $T^e_c$ 和自车到世界变换 $T^g_e$：

$$
T^g_c=T^g_eT^e_c.
$$

世界点变到相机：

$$
\tilde p_c=(T^g_c)^{-1}\tilde p_g.
$$

相机内参 $K$ 投影：

$$
\begin{bmatrix}\tilde u\\\tilde v\\\tilde w\end{bmatrix}
=Kp_c,
\qquad
(u,v)=\left(\frac{\tilde u}{\tilde w},\frac{\tilde v}{\tilde w}\right). \tag{5}
$$

只保留相机深度 $z_c>0$ 且像素在图像范围内的点。

## 6. ADE 与 FDE

预测位置 $\hat p_i$，真值 $p_i^*$：

$$
\operatorname{ADE}_H=\frac1H\sum_{i=1}^{H}\|\hat p_i-p_i^*\|_2, \tag{6}
$$

$$
\operatorname{FDE}_H=\|\hat p_H-p_H^*\|_2. \tag{7}
$$

nuScenes 关键帧间隔 0.5 s，因此 1/2/3 s 分别对应前 2/4/6 个未来点。不能把 1 s 真值的前两点与预测的第 2–3 点相减；固定上游 `ade1s` 恰好存在这一错位，本仓库已纠正。

## 7. 误差来自哪里

总轨迹误差不是单一模型误差，可以分解为：

$$
e_{traj}\leftarrow
e_{vision}+e_{reasoning}+e_{format}+e_{control}+e_{integration}+e_{frame}.
$$

- 视觉：遮挡、夜间、远距离；
- 推理：错判意图或关键对象；
- 格式：对数、括号、数量解析失败；
- 控制：速度和曲率数值不合理；
- 积分：采样周期、单位或数值方法错误；
- 坐标：世界/自车/相机变换混淆。

因此一张“看起来顺滑”的轨迹图不能证明驾驶安全。

下一步：[训练全流程](05_training_guide.md)。

