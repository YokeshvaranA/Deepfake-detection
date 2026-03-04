param(
    [double]$Real = 62.0,
    [double]$Fake = 38.0
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$srcRoot = Join-Path $projectRoot "src"
$outRoot = Join-Path $projectRoot "out"

if (!(Test-Path $outRoot)) {
    New-Item -ItemType Directory -Path $outRoot | Out-Null
}

$javacPath = Get-ChildItem "C:\Program Files" -Recurse -Filter javac.exe -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName

if (-not $javacPath) {
    throw "javac not found. Install JDK 17+ and retry."
}

& $javacPath -d $outRoot (Join-Path $srcRoot "com\truthguard\PredictionSummary.java")

$javaPath = Join-Path (Split-Path -Parent $javacPath) "java.exe"
& $javaPath -cp $outRoot com.truthguard.PredictionSummary $Real $Fake
