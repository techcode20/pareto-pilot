# ParetoPilot launcher: builds the frontend (if needed), starts the API
# server on http://127.0.0.1:8000 and opens it in your browser.
# IMPORTANT: open the app via this URL - double-clicking the .html files
# will show a blank page (browsers block the JS bundle from file://).
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$frontend = Join-Path $root "frontend"
$venvPy = Join-Path $root ".venv\Scripts\python.exe"
$url = "http://127.0.0.1:8000/"

if (-not (Test-Path $venvPy)) {
    Write-Host ".venv not found - running .\setup.ps1 first (one-time setup)..."
    & (Join-Path $root "setup.ps1")
    if (-not (Test-Path $venvPy)) { throw "Setup did not create .venv - see setup output above" }
}
$python = $venvPy

if (-not (Test-Path (Join-Path $frontend "dist\index.html"))) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        throw "Frontend not built and Node.js/npm not found on PATH. Install Node.js 18+ from https://nodejs.org, then re-run .\run.ps1 (or run .\setup.ps1)."
    }
    Write-Host "Building frontend..."
    Push-Location $frontend
    try {
        if (-not (Test-Path "node_modules")) { npm install }
        npm run build
        if (-not $?) { throw "Frontend build failed" }
    } finally { Pop-Location }
}

Write-Host "Starting ParetoPilot API at $url  (Ctrl+C to stop)"
$server = Start-Process -FilePath $python `
    -ArgumentList "-m", "uvicorn", "pp.api:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $root -PassThru

for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
        Start-Process $url
        break
    } catch { }
}

Wait-Process -Id $server.Id
