$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"
$pythonExe = Join-Path $backendDir ".venv311\Scripts\python.exe"
$nodeDir = "C:\Program Files\nodejs"
$nodeExe = Join-Path $nodeDir "node.exe"
$npmCli = Join-Path $nodeDir "node_modules\npm\bin\npm-cli.js"

if (!(Test-Path $pythonExe)) {
    throw "Backend Python environment not found at $pythonExe. Create it with: py -3.11 -m venv backend/.venv311"
}

if (!(Test-Path $nodeExe) -or !(Test-Path $npmCli)) {
    throw "Node.js runtime not found under $nodeDir. Install Node.js LTS and retry."
}

$backendApp = Join-Path $backendDir "app.py"
$backendCmd = "$env:FLASK_PORT='5001'; $env:FLASK_DEBUG='0'; & `"$pythonExe`" `"$backendApp`""

Start-Process powershell -WorkingDirectory $backendDir -ArgumentList @(
    "-NoExit",
    "-Command",
    $backendCmd
) | Out-Null

$frontendCmd = "$env:Path='${nodeDir};' + $env:Path; $env:VITE_API_URL='http://127.0.0.1:5001'; & `"$nodeExe`" `"$npmCli`" run dev -- --host 127.0.0.1 --port 5173"
Start-Process powershell -WorkingDirectory $frontendDir -ArgumentList @(
    "-NoExit",
    "-Command",
    $frontendCmd
) | Out-Null

function Wait-UrlReady {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [int]$Attempts = 45,
        [int]$DelaySeconds = 2
    )

    for ($i = 0; $i -lt $Attempts; $i++) {
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3
            if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 500) {
                return $true
            }
        } catch {
            Start-Sleep -Seconds $DelaySeconds
        }
    }

    return $false
}

$backendReady = Wait-UrlReady -Url "http://127.0.0.1:5001/health" -Attempts 60 -DelaySeconds 2
$frontendReady = Wait-UrlReady -Url "http://127.0.0.1:5173/" -Attempts 30 -DelaySeconds 2

Write-Host "TruthGuard AI launch initiated."
Write-Host "Backend:  http://127.0.0.1:5001"
Write-Host "Frontend: http://127.0.0.1:5173"
Write-Host "Java Health: http://127.0.0.1:5001/java/health"
Write-Host "Backend Ready: $backendReady"
Write-Host "Frontend Ready: $frontendReady"
