param(
    [string]$ExistingDataRoot = '',
    [string]$ProjectRoot = ''
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$ProjectRoot = [IO.Path]::GetFullPath($ProjectRoot)
$dataParent = Join-Path $ProjectRoot 'data'
$dataRoot = Join-Path $dataParent 'nuscenes'
New-Item -ItemType Directory -Force -Path $dataParent | Out-Null

if (-not [string]::IsNullOrWhiteSpace($ExistingDataRoot)) {
    $resolved = (Resolve-Path -LiteralPath $ExistingDataRoot).Path
    if (-not (Test-Path -LiteralPath (Join-Path $resolved 'v1.0-mini'))) {
        throw "The existing root is not nuScenes mini: $resolved"
    }
    if (-not (Test-Path -LiteralPath $dataRoot)) {
        New-Item -ItemType Junction -Path $dataRoot -Target $resolved | Out-Null
    }
    Write-Host "PASS: reusing nuScenes mini at $resolved"
    exit 0
}

if (Test-Path -LiteralPath (Join-Path $dataRoot 'v1.0-mini')) {
    Write-Host "PASS: nuScenes mini already exists at $dataRoot"
    exit 0
}

$downloadDir = Join-Path $ProjectRoot 'artifacts\downloads'
$archive = Join-Path $downloadDir 'v1.0-mini.tgz'
New-Item -ItemType Directory -Force -Path $downloadDir, $dataRoot | Out-Null
$url = 'https://motional-nuscenes.s3-ap-southeast-1.amazonaws.com/public/v1.0/v1.0-mini.tgz'
curl.exe -L --fail --retry 10 --retry-all-errors -C - -o $archive $url
if ($LASTEXITCODE -ne 0) { throw 'nuScenes mini download failed' }

$expectedBytes = 4168148189
$actualBytes = (Get-Item -LiteralPath $archive).Length
if ($actualBytes -ne $expectedBytes) {
    throw "nuScenes mini length mismatch: expected $expectedBytes, got $actualBytes"
}
tar.exe -xzf $archive -C $dataRoot
if ($LASTEXITCODE -ne 0) { throw 'nuScenes mini extraction failed' }
Write-Host "PASS: nuScenes mini downloaded and extracted to $dataRoot"

