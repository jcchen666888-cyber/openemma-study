# 易错点与诊断树

## 1. 下载与缓存

### Xet 创建了分片但一直是 0 bytes

**症状**：`.locks` 和多个 `.incomplete` 出现，十分钟后长度仍为 0。

**根因**：本机代理能访问 Hugging Face 页面，但不能访问 Xet/CAS 数据端点。

**处理**：

```powershell
$env:HF_HUB_DISABLE_XET='1'
conda run -n openemma-study python scripts\download_model.py
```

不要删掉非零 `.incomplete`；标准 HTTP 会 Range 续传。

### 下载到几 GB 后 `IncompleteRead`

这是连接断流，不代表已下载部分损坏。重新调用固定 revision 的下载器。脚本最多重试 10 次，每次验证五个分片后才成功退出，不会无限睡眠。

### Windows 提示不能创建 symlink

非管理员、未启用 Developer Mode 时 Hugging Face 使用退化缓存。单 revision 可正常运行，但不同 snapshot 可能重复占空间。本文只固定一个 revision；不要为了省几 GB 在任务中途修改系统安全设置。

## 2. 环境

### `flash-attn` 在 Windows 编译失败

Qwen2-VL 本次使用 PyTorch SDPA，不要求 `flash-attn`。不要执行上游未分平台的整份 requirements 后再为编译器报错排错。

### `ModuleNotFoundError: pkg_resources`

新 setuptools 移除了旧项目依赖的兼容模块。视觉专家固定：

```powershell
conda run -n openemma-study python -m pip install setuptools==80.9.0
```

### Conda 最后报 GBK `UnicodeEncodeError`，但图片已生成

Ultralytics 输出包含 Unicode 进度符号，旧 PowerShell/Conda 包装器用 GBK 回显时失败。先检查目标文件和子进程退出位置；随后直接调用环境解释器，避免把“包装器回显失败”误诊为 CUDA 推理失败。

### `torch.cuda.is_available()` 为真仍不够

必须实际运行 BF16 CUDA 矩阵乘。驱动能被枚举，不代表 PyTorch wheel、CUDA runtime 和架构真正兼容。

## 3. 上游代码

### Qwen2.5 总是先报本地路径不存在

固定上游把 Qwen2.5 路径写死为 `/root/OpenEMMA/models/Qwen2.5-VL-3B-Instruct`，Windows 必然失败后才 fallback 到 Qwen2-VL-7B。本文直接加载固定的 Qwen2-VL snapshot。

### 为什么不直接 `pip install openemma`

README 宣布 PyPI 包，但 GitHub 固定提交没有 `setup.py`/`pyproject.toml`，源码入口与 PyPI 发布物不一定完全一致。研究复现必须固定实际运行的代码与权重；本文以 GitHub 提交为准。

### `--plot False` 仍然绘图

上游使用 `argparse type=bool`，而 `bool("False")` 是 `True`。正确做法是 `action='store_true'/'store_false'` 或显式解析布尔字符串。

### 运行时间远超预期

上游只过滤到两个 scene，但仍遍历每个可用滑动窗口；每个 OpenEMMA 窗口包含四次大模型生成，解析失败还会重试。本文默认只跑一个窗口。

## 4. 数据与单位

### 时间戳不是严格 0.500 s

nuScenes 名义 2 Hz，但个别相邻关键帧约为 0.40/0.60 s。检查 token 链严格递增与中位数，不要用 `allclose(..., atol=0.01)` 误判数据损坏。论文协议仍按 0.5 s 计算时，要在报告中声明近似。

### 预测轨迹转弯夸张 100 倍

提示词使用 `curvature × 100`，解析后忘记除以 100。检查原始字符串、解析数组和积分输入三层。

### 速度大约只有真实值一半

把相邻关键帧位移直接当作速度，漏除 $\Delta t=0.5$ s。单位必须是 m/s。

### 左右转反了

世界/自车坐标通常 y 轴向左或按全局地图定义；图像 y 轴向下。曲率符号不能从图像像素叉积直接沿用。用一个已知左转场景画轨迹验证。

## 5. VLM 输出

### 少于 10 对控制

保留原始输出，判为格式失败。可以有限次数重试或使用 constrained decoding，但不能静默用最后一对补齐后仍称为真实模型输出。

### 输出有解释文字

正则可能仍能提取数值，但训练/评估应分别记录“严格格式成功率”和“宽松可解析率”。只看 ADE 会掩盖接口不稳定。

### 相同输入结果不同

采样解码会引入随机性。本文用 `do_sample=False`；仍需记录模型 revision、processor、图片预处理和生成长度。GPU kernel 的微小非确定性通常不会像采样那样改变整段文本，但不能假设绝对 bitwise 一致。

## 6. 轨迹与指标

### 图像上没有红线

依次检查：

1. 预测世界点的 z 是否取地面高度；
2. `sensor→ego→global` 是否按正确方向组合；
3. 世界到相机是否取逆；
4. 相机深度是否为正；
5. 内参除法是否用第三维；
6. 点是否落在图像范围。

### 1 s ADE 与手算不一致

1 s 对应前两个未来点，预测和真值必须使用同一索引。固定上游把前两个真值与预测第 2–3 点比较；本文改为同索引。

### 轨迹平滑但误差很大

运动学积分天然产生连续曲线，不代表控制语义正确。分别画速度、曲率、世界轨迹和相机投影，并查看原始 rationale 是否误判了停车、转弯或关键对象。

## 7. 训练

### mini 上 loss 下降很快

重叠窗口极易记忆，同一 scene 随机拆分会泄漏。mini 只能验证 forward/backward/save/resume，不可作为泛化结论。

### token loss 下降但数字很差

字符/token 交叉熵不表达数值距离。检查目标格式一致性，并考虑结构化控制头、控制 MAE 与轨迹辅助损失。

### LoRA 恢复后学习率从头开始

你只加载了 adapter，而没有恢复 optimizer、scheduler 和 global step。区分“用 adapter 初始化新实验”和“原地续训”。

下一步：[详细自测](07_self_test.md)。

