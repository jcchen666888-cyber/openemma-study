param(
    [string]$CondaEnv = 'openemma-study',
    [string]$ProjectRoot = ''
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$ProjectRoot = [IO.Path]::GetFullPath($ProjectRoot)
$envInfo = conda env list --json | ConvertFrom-Json
$envRoot = $envInfo.envs | Where-Object { (Split-Path -Leaf $_) -eq $CondaEnv } | Select-Object -First 1
if (-not $envRoot) { throw "Conda environment not found: $CondaEnv" }
$python = Join-Path $envRoot 'python.exe'
$env:PYTHONUTF8 = '1'

& $python (Join-Path $ProjectRoot 'scripts\verify_setup.py') --root $ProjectRoot
if ($LASTEXITCODE -ne 0) { throw 'Asset verification failed' }

& $python (Join-Path $ProjectRoot 'demo\minimal_openemma_loop.py') --self-test --no-show
if ($LASTEXITCODE -ne 0) { throw 'Teaching demo failed' }

& $python (Join-Path $ProjectRoot 'scripts\run_yolo3d_sample.py')
if ($LASTEXITCODE -ne 0) { throw 'OpenEMMA visual-specialist inference failed' }

& $python (Join-Path $ProjectRoot 'scripts\run_openemma_mini.py')
if ($LASTEXITCODE -ne 0) { throw 'OpenEMMA mini inference failed' }

Write-Host 'PASS: complete OpenEMMA study loop finished'
