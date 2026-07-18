param(
    [string]$ProjectRoot = ''
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$ProjectRoot = [IO.Path]::GetFullPath($ProjectRoot)
$revision = '8403ea636696c5c10e8fdeca566410de0a07e449'
$deps = Join-Path $ProjectRoot '_deps'
$target = Join-Path $deps 'OpenEMMA-main'
New-Item -ItemType Directory -Force -Path $deps | Out-Null

if (Test-Path -LiteralPath (Join-Path $target 'main.py')) {
    Write-Host "PASS: upstream source already exists at $target"
    exit 0
}
if (Test-Path -LiteralPath $target) {
    $resolvedTarget = (Resolve-Path -LiteralPath $target).Path
    $expectedTarget = [IO.Path]::GetFullPath($target)
    if ($resolvedTarget -ne $expectedTarget -or -not $expectedTarget.StartsWith($ProjectRoot)) {
        throw "Refusing to remove unexpected path: $resolvedTarget"
    }
    Remove-Item -LiteralPath $resolvedTarget -Recurse -Force
}

git clone https://github.com/taco-group/OpenEMMA.git $target
if ($LASTEXITCODE -eq 0) {
    git -C $target checkout $revision
    if ($LASTEXITCODE -ne 0) { throw 'OpenEMMA checkout failed' }
    Write-Host "PASS: checked out OpenEMMA $revision"
    exit 0
}

if (Test-Path -LiteralPath $target) {
    $resolvedTarget = (Resolve-Path -LiteralPath $target).Path
    if ($resolvedTarget -ne [IO.Path]::GetFullPath($target)) {
        throw "Refusing to remove unexpected clone path: $resolvedTarget"
    }
    Remove-Item -LiteralPath $resolvedTarget -Recurse -Force
}

$sourceDir = Join-Path $ProjectRoot 'artifacts\source'
$extractDir = Join-Path $sourceDir 'extract'
$archive = Join-Path $sourceDir 'OpenEMMA.zip'
New-Item -ItemType Directory -Force -Path $sourceDir | Out-Null
if (Test-Path -LiteralPath $extractDir) {
    $resolvedExtract = (Resolve-Path -LiteralPath $extractDir).Path
    if ($resolvedExtract -ne [IO.Path]::GetFullPath($extractDir)) {
        throw "Refusing to remove unexpected extraction path: $resolvedExtract"
    }
    Remove-Item -LiteralPath $resolvedExtract -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $extractDir | Out-Null
$url = "https://codeload.github.com/taco-group/OpenEMMA/zip/$revision"
Invoke-WebRequest -Uri $url -OutFile $archive
Expand-Archive -LiteralPath $archive -DestinationPath $extractDir -Force
$source = Get-ChildItem -LiteralPath $extractDir -Directory | Select-Object -First 1
if (-not $source -or -not (Test-Path -LiteralPath (Join-Path $source.FullName 'main.py'))) {
    throw 'GitHub source archive did not contain OpenEMMA main.py'
}
Move-Item -LiteralPath $source.FullName -Destination $target
Write-Host "PASS: fetched OpenEMMA $revision through the GitHub source archive"

