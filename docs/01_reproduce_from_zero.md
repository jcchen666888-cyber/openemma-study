# 从零完成 OpenEMMA 小样本复现

本文面向一台带 NVIDIA GPU 的 Windows 11 电脑。所有命令都给出成功判据；不要跳过校验直接看最后图片。

## 1. 硬件与软件

推荐：

- NVIDIA GPU，BF16 推理建议至少 20–24 GB 显存；
- 内存至少 32 GB；
- 磁盘预留 50 GiB；
- Git、Conda、PowerShell 5.1+；
- 支持 CUDA 12.4 wheel 的 NVIDIA 驱动。

本机为 2 × RTX 4090 D 48 GB，但本次只需要一张卡。第二张卡不提高单进程 `device_map="auto"` 的必要性。

## 2. 获取学习仓库

```powershell
git clone https://github.com/jcchen666888-cyber/openemma-study.git C:\E2E\openemma
Set-Location C:\E2E\openemma
```

大模型、数据和 `_deps` 不在 Git 中。

## 3. 获取固定上游源码

优先使用 Git：

```powershell
New-Item -ItemType Directory -Force _deps | Out-Null
git clone https://github.com/taco-group/OpenEMMA.git _deps\OpenEMMA-main
git -C _deps\OpenEMMA-main checkout 8403ea636696c5c10e8fdeca566410de0a07e449
```

若 `github.com:443` 被重置，可从 GitHub 官方归档下载：

```powershell
New-Item -ItemType Directory -Force artifacts\source,_deps | Out-Null
Invoke-WebRequest `
  https://codeload.github.com/taco-group/OpenEMMA/zip/8403ea636696c5c10e8fdeca566410de0a07e449 `
  -OutFile artifacts\source\OpenEMMA.zip
Expand-Archive artifacts\source\OpenEMMA.zip _deps -Force
```

归档模式的解压目录带提交后缀，运行脚本时用 `--upstream-root` 指向它，或改名为 `_deps/OpenEMMA-main`。

## 4. 独立环境

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
```

这里故意不在 Windows 安装 `flash-attn`。Qwen2-VL 使用 PyTorch SDPA；`flash-attn` 是可选加速项，在 Windows 上经常要求额外编译链，不能为了满足上游一行 requirements 而破坏可复现性。

成功末行：

```text
PASS: openemma-study environment is ready
```

## 5. 数据

已有 nuScenes mini 时使用目录联接，避免复制：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\prepare_data.ps1 `
  -ExistingDataRoot C:\path\to\nuscenes
```

没有数据时：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\prepare_data.ps1
```

下载脚本只使用同一个 S3 对象，不要在不同镜像之间混用 `curl -C -`。不同端点若对象版本或长度不同，会把两个文件错误拼接成一个“大小看似接近”的损坏 tar。

SDK 校验：

```powershell
conda run -n openemma-study python -c `
  "from nuscenes import NuScenes; n=NuScenes(version='v1.0-mini',dataroot='data/nuscenes',verbose=False); print(len(n.scene),len(n.sample),len(n.sample_data))"
```

预期：`10 404 31206`。

## 6. 下载 Qwen2-VL

```powershell
$env:HF_HUB_DISABLE_XET='1'
conda run -n openemma-study python .\scripts\download_model.py
```

固定模型提交：

```text
eed13092ef92e448dd6875b2a00151bd3f7db0ac
```

本机代理无法建立 Xet 通道，因此脚本默认可切换标准 HTTP，并在断流后有限次数续传。成功判据不是“进度条到 100%”，而是模型索引引用的 5 个分片全部存在且总大小正确。

## 7. YOLO3D 权重

上游源码已经包含 `yolo11n_nuimages.pt`。3D 回归器需要额外下载：

```powershell
Set-Location _deps\OpenEMMA-main\openemma\YOLO3D\weights
conda run -n openemma-study python get_weights.py --weights resnet18
Set-Location C:\E2E\openemma
```

本机实测 `resnet18.pkl` 为 298 MB，SHA256：

```text
186980839060EA2D4BC9E83DE04B856384604F9A9AAF1C23A7D6143B24F21186
```

固定上游中的 `yolo11n_nuimages.pt` 为 5,482,771 bytes，SHA256：

```text
58146FCF65A121F66062BC79789A96591B805B138C9C30B184EFFD3CE98435D4
```

## 8. 资产与 GPU 校验

```powershell
conda run -n openemma-study python .\scripts\verify_setup.py
```

它会检查数据数量、目标 scene、模型 revision、五个分片和真实 CUDA。

## 9. 先运行透明 Demo

```powershell
conda run -n openemma-study python .\demo\minimal_openemma_loop.py --self-test --no-show
```

预期：`PASS: 5/5 mathematical and closed-loop self-tests`。

## 10. 视觉专家

```powershell
conda run -n openemma-study python .\scripts\run_yolo3d_sample.py
```

产生：

- `outputs/sample/yolo3d.json`：2D 类别和框；
- `outputs/sample/yolo3d.png`：2D 框与估计 3D 框。

如果 Conda 的 GBK 输出包装器被 Ultralytics 的 Unicode 进度符号触发，可直接使用环境解释器：

```powershell
$envRoot = (conda env list --json | ConvertFrom-Json).envs |
  Where-Object { (Split-Path $_ -Leaf) -eq 'openemma-study' } |
  Select-Object -First 1
& (Join-Path $envRoot 'python.exe') .\scripts\run_yolo3d_sample.py
```

## 11. Qwen2-VL 规划

```powershell
& (Join-Path $envRoot 'python.exe') .\scripts\run_openemma_mini.py
```

运行器只做一个窗口，避免上游默认遍历整场景。它使用贪心解码并保存：

- `input_cam_front.jpg`；
- `prediction.json`；
- `prediction.png`。

JSON 必须包含四段原始回答、20 个 token、历史控制、未来控制、10 个预测点、10 个真值点、ADE/FDE、耗时和版本。

## 12. 一键复跑

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1
```

若失败，先看 [诊断树](06_troubleshooting.md)，不要随机升级 Transformers、Torch 或 Ultralytics。
