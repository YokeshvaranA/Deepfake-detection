param(
    [Parameter(Mandatory = $true)][string]$RealSource,
    [Parameter(Mandatory = $true)][string]$FakeSource,
    [string]$DatasetDir = "..\datasets\image",
    [switch]$Recurse,
    [switch]$ClearTarget,
    [switch]$DryRun,
    [int]$MaxPerClass = 0
)

$ErrorActionPreference = "Stop"

function Get-ImageFiles {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$Recurse
    )

    if (!(Test-Path $Path)) {
        throw "Source path not found: $Path"
    }

    $supportedExtensions = @('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    $search = if ($Recurse) { "-Recurse" } else { "" }

    if ($Recurse) {
        return Get-ChildItem -Path $Path -File -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $supportedExtensions -contains $_.Extension.ToLower() }
    }

    return Get-ChildItem -Path $Path -File -ErrorAction SilentlyContinue |
        Where-Object { $supportedExtensions -contains $_.Extension.ToLower() }
}

function Filter-ByClassPath {
    param(
        [Parameter(Mandatory = $true)]$Files,
        [Parameter(Mandatory = $true)][string]$ClassName
    )

    $classLower = $ClassName.ToLower()
    return $Files | Where-Object {
        $path = $_.FullName.ToLower()
        $path -match "[\\/]$classLower[\\/]"
    }
}

function Copy-ClassFiles {
    param(
        [Parameter(Mandatory = $true)]$Files,
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [Parameter(Mandatory = $true)][string]$Prefix,
        [switch]$DryRun
    )

    New-Item -Path $TargetDir -ItemType Directory -Force | Out-Null

    $copied = 0
    foreach ($file in $Files) {
        $ext = $file.Extension.ToLower()
        $newName = "{0}_{1}{2}" -f $Prefix, ([Guid]::NewGuid().ToString('N')), $ext
        $dest = Join-Path $TargetDir $newName

        if ($DryRun) {
            Write-Host "DRY-RUN: $($file.FullName) -> $dest"
        } else {
            Copy-Item -Path $file.FullName -Destination $dest -Force
        }
        $copied++
    }

    return $copied
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$datasetRoot = Resolve-Path (Join-Path $scriptDir $DatasetDir) -ErrorAction SilentlyContinue
if (-not $datasetRoot) {
    $datasetRootPath = Join-Path $scriptDir $DatasetDir
    New-Item -Path $datasetRootPath -ItemType Directory -Force | Out-Null
    $datasetRoot = Resolve-Path $datasetRootPath
}

$datasetRoot = $datasetRoot.Path
$realTarget = Join-Path $datasetRoot "real"
$fakeTarget = Join-Path $datasetRoot "fake"

if ($ClearTarget) {
    if (Test-Path $realTarget) {
        Get-ChildItem -Path $realTarget -File -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force
    }
    if (Test-Path $fakeTarget) {
        Get-ChildItem -Path $fakeTarget -File -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force
    }
}

$realFiles = Get-ImageFiles -Path $RealSource -Recurse:$Recurse
$fakeFiles = Get-ImageFiles -Path $FakeSource -Recurse:$Recurse

if ((Resolve-Path $RealSource).Path -eq (Resolve-Path $FakeSource).Path) {
    $realFiles = Filter-ByClassPath -Files $realFiles -ClassName "real"
    $fakeFiles = Filter-ByClassPath -Files $fakeFiles -ClassName "fake"
}

if ($MaxPerClass -gt 0) {
    $realFiles = $realFiles | Select-Object -First $MaxPerClass
    $fakeFiles = $fakeFiles | Select-Object -First $MaxPerClass
}

if ($realFiles.Count -eq 0 -or $fakeFiles.Count -eq 0) {
    throw "No image files found. real=$($realFiles.Count) fake=$($fakeFiles.Count)"
}

$realCopied = Copy-ClassFiles -Files $realFiles -TargetDir $realTarget -Prefix "real" -DryRun:$DryRun
$fakeCopied = Copy-ClassFiles -Files $fakeFiles -TargetDir $fakeTarget -Prefix "fake" -DryRun:$DryRun

Write-Host "Import complete."
Write-Host "Dataset: $datasetRoot"
Write-Host "Real copied: $realCopied"
Write-Host "Fake copied: $fakeCopied"
Write-Host "Next: powershell -ExecutionPolicy Bypass -File .\run_training.ps1 -DatasetDir ..\datasets\image -Epochs 12 -BatchSize 16"
