# OpenEMMA Study：从零复现、公式推导与训练教学

这是一个以 **OpenEMMA** 为唯一主线的中文学习仓库。目标不是只把上游 `main.py` 跑起来，而是建立一条可以检查证据的最小闭环：固定源码与模型版本、准备 nuScenes、理解 Chain-of-Thought 推理、预测速度与曲率、积分成未来轨迹、运行视觉专家、计算误差，并知道如果要训练应该怎样组织数据与损失。

> 本项目执行的是官方预训练模型的小样本推理，不执行完整训练。训练章节会完整讲清论文中的 YOLO11n 微调，以及 VLM SFT/LoRA 的教学扩展，但不会把未运行的训练写成实验结果。

![OpenEMMA Qwen2-VL 小样本预测](outputs/sample/prediction.png)

## 已验证的最小闭环

```text
nuScenes CAM_FRONT + 5 秒历史自车状态
          ↓
Qwen2-VL 场景描述 / 关键对象 / 驾驶意图
          ↓
10 组未来 [速度, 曲率]
          ↓
运动学积分得到 5 秒未来轨迹
          ↓
投影回相机 + ADE/FDE + 结构化 JSON
```

视觉专家分支独立使用论文提供的 `yolo11n_nuimages.pt` 和 YOLO3D ResNet18 权重，输出 2D/3D 框：

![OpenEMMA YOLO3D 结果](outputs/sample/yolo3d.png)

## 本机实测

| 项目 | 结果 |
|---|---|
| 系统/GPU | Windows 11，2 × RTX 4090 D 48 GB |
| 环境 | Python 3.10，PyTorch 2.5.1+cu124，Transformers 4.49.0 |
| OpenEMMA | `8403ea636696c5c10e8fdeca566410de0a07e449` |
| VLM | Qwen2-VL-7B-Instruct `eed13092ef92e448dd6875b2a00151bd3f7db0ac` |
| 数据 | nuScenes mini：10 scenes / 404 samples / 31,206 sample_data |
| 样本 | `scene-0103`，10 帧历史 + 10 帧未来，间隔 0.5 s |
| 数学自测 | `PASS: 5/5` |
| 视觉专家 | 成功生成 YOLO11n + YOLO3D 可视化 |
| VLM 规划 | ADE@1/2/3/5s = 0.2005 / 1.1990 / 3.0545 / 8.6861 m |
| 5 秒终点误差 | FDE@5s = 22.5963 m |
| 空间 | 本任务新增 21.07 GiB；含已有 mini 从零总计 26.53 GiB |

模型输出几乎复述了历史控制，因此长时域明显漂移。完整原始回答、误差解释与实验边界见 [实验报告](docs/08_experiment_report.md)。

## 最短运行路径

已经准备好本项目环境、数据和权重时：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1
```

只运行透明教学闭环：

```powershell
conda run -n openemma-study python .\demo\minimal_openemma_loop.py --self-test --no-show
```

全新机器请从 [从零复现教程](docs/01_reproduce_from_zero.md) 开始。脚本固定模型和上游提交，不会默默跟随远端 `main` 漂移。

## 学习路线

1. [范围、空间与验收标准](docs/00_scope_and_space.md)：区分论文复现、小样本推理与训练。
2. [从零完成小样本复现](docs/01_reproduce_from_zero.md)：环境、数据、权重、运行和结果检查。
3. [数据流水线](docs/02_data_pipeline.md)：从 nuScenes token 到图像、历史状态和未来监督。
4. [OpenEMMA 架构](docs/03_architecture.md)：CoT、控制量生成、视觉专家与输出。
5. [公式推导](docs/04_math.md)：离散曲率、运动学积分、投影、ADE/FDE。
6. [训练全流程教学](docs/05_training_guide.md)：论文训练事实、YOLO11n 和 VLM LoRA 扩展。
7. [易错点与诊断树](docs/06_troubleshooting.md)：真实遇到的网络、缓存、依赖与数值问题。
8. [详细自测](docs/07_self_test.md)：概念、手算、代码、训练与真实复现验收。
9. [本机实验报告](docs/08_experiment_report.md)：哈希、原始回答、指标、耗时和边界。

## 为什么不直接照抄上游命令

固定提交的上游入口具有研究代码常见的可移植性问题：

- Qwen2.5 路径硬编码为 `/root/OpenEMMA/models/...`；
- 模块导入时加载全部可选 LLaVA/YOLO 依赖；
- 默认遍历两个完整 scene，没有 `--max-samples`；
- 本地 VLM 实际只读当前图像，但提示词描述的是 10 帧；
- 速度没有除以 0.5 s，积分时间网格与论文的采样周期不一致；
- `--plot` 使用 `type=bool`，传入字符串 `False` 仍会得到真值；
- 1 s ADE 的索引与预测轨迹错开一帧；
- 网络调用和结构化文本解析缺少有限重试与完整性断言。

本仓库不篡改下载的上游源码，而是用一个受边界约束的运行器复现其核心方法，并把每个差异写入报告。

## 目录

```text
.
├── README.md
├── demo
│   ├── minimal_openemma_loop.py
│   └── minimal_openemma_loop.png
├── docs
│   └── 00 ... 08
├── outputs/sample
│   ├── prediction.json
│   ├── prediction.png
│   ├── yolo3d.json
│   └── yolo3d.png
├── requirements-windows.txt
└── scripts
    ├── setup_env.ps1
    ├── prepare_data.ps1
    ├── download_model.py
    ├── verify_setup.py
    ├── run_yolo3d_sample.py
    ├── run_openemma_mini.py
    └── run_all.ps1
```

`_deps/`、`artifacts/`、`data/`、模型权重和大部分运行输出均被 Git 忽略。

## 上游与许可

- OpenEMMA：[taco-group/OpenEMMA](https://github.com/taco-group/OpenEMMA)
- 论文：[OpenEMMA: Open-Source Multimodal Model for End-to-End Autonomous Driving](https://arxiv.org/abs/2412.15208)
- 模型：[Qwen/Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
- 数据：[nuScenes](https://www.nuscenes.org/nuscenes)

本仓库原创文档和教学脚本采用 MIT License。OpenEMMA、Qwen、nuScenes、Ultralytics 及 YOLO3D 仍受各自许可证约束；本仓库不重新分发数据集和大模型权重。
