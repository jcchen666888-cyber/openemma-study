param(
    [string]$CondaEnv = 'openemma-study',
    [string]$ProjectRoot = ''
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$ProjectRoot = [IO.Path]::GetFullPath($ProjectRoot)

$envList = conda env list --json | ConvertFrom-Json
$exists = $envList.envs | Where-Object { (Split-Path -Leaf $_) -eq $CondaEnv }
if (-not $exists) {
    conda create -n $CondaEnv python=3.10 pip -y
    if ($LASTEXITCODE -ne 0) { throw 'Conda environment creation failed' }
}

conda run -n $CondaEnv python -m pip install `
    torch==2.5.1 torchvision==0.20.1 `
    --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }

conda run -n $CondaEnv python -m pip install `
    -r (Join-Path $ProjectRoot 'requirements-windows.txt')
if ($LASTEXITCODE -ne 0) { throw 'OpenEMMA dependency installation failed' }

conda run -n $CondaEnv python -c `
    "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA smoke test failed' }

Write-Host 'PASS: openemma-study environment is ready'

