param(
    [Parameter(Mandatory = $true)][string]$DatasetDir,
    [int]$Epochs = 12,
    [int]$BatchSize = 16,
    [int]$ImgSize = 160,
    [int]$FineTuneEpochs = 1,
    [int]$FineTuneLayers = 20,
    [double]$FakeClassWeightMultiplier = 1.0,
    [int]$MaxCalibrationSamples = 200,
    [int]$MaxTestMetricSamples = 400,
    [int]$EvalMaxSamples = 500,
    [int]$NumParallelCalls = 1,
    [int]$PrefetchSize = 1,
    [switch]$DisableOneDNN = $true
)

$ErrorActionPreference = "Stop"

$trainingDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$pythonExe = Join-Path $backendDir ".venv311\Scripts\python.exe"

if (!(Test-Path $pythonExe)) {
    throw "Python environment not found: $pythonExe"
}

if (!(Test-Path $DatasetDir)) {
    throw "Dataset directory not found: $DatasetDir"
}

$realDir = Join-Path $DatasetDir "real"
$fakeDir = Join-Path $DatasetDir "fake"
if (!(Test-Path $realDir) -or !(Test-Path $fakeDir)) {
    throw "Dataset must contain 'real' and 'fake' subfolders."
}

$supportedExtensions = @('.jpg', '.jpeg', '.png', '.bmp', '.webp')
$realCount = (Get-ChildItem -Path $realDir -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $supportedExtensions -contains $_.Extension.ToLower() }).Count
$fakeCount = (Get-ChildItem -Path $fakeDir -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $supportedExtensions -contains $_.Extension.ToLower() }).Count
if ($realCount -eq 0 -or $fakeCount -eq 0) {
    throw "Dataset is empty. Found real=$realCount, fake=$fakeCount. Add labeled images first."
}

Write-Host "Training dataset check passed: real=$realCount fake=$fakeCount"

$trainScript = Join-Path $trainingDir "train_hybrid_image.py"
$evalScript = Join-Path $trainingDir "evaluate_hybrid_image.py"

if ($DisableOneDNN) {
    $env:TF_ENABLE_ONEDNN_OPTS = "0"
}

& $pythonExe $trainScript --dataset-dir $DatasetDir --model-dir (Join-Path $backendDir "model") --epochs $Epochs --batch-size $BatchSize --img-size $ImgSize --finetune-epochs $FineTuneEpochs --finetune-layers $FineTuneLayers --fake-class-weight-multiplier $FakeClassWeightMultiplier --max-calibration-samples $MaxCalibrationSamples --max-test-metric-samples $MaxTestMetricSamples --num-parallel-calls $NumParallelCalls --prefetch-size $PrefetchSize
if ($LASTEXITCODE -ne 0) {
    throw "Training failed with exit code $LASTEXITCODE"
}

& $pythonExe $evalScript --dataset-dir $DatasetDir --model-path (Join-Path $backendDir "model\hybrid_cnn_vit_image_model.h5") --thresholds-path (Join-Path $backendDir "model\thresholds.json") --output (Join-Path $backendDir "model\image_eval_report.json") --batch-size $BatchSize --img-size $ImgSize --max-samples $EvalMaxSamples --num-parallel-calls $NumParallelCalls --prefetch-size $PrefetchSize
if ($LASTEXITCODE -ne 0) {
    throw "Evaluation failed with exit code $LASTEXITCODE"
}

Write-Host "Training + evaluation complete."
