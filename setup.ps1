# ParetoPilot one-time setup: creates .venv, installs Python deps, installs
# and builds the frontend. Run once after cloning; afterwards use .\run.ps1.
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venvPy = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python 3.12+ not found on PATH. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then re-run .\setup.ps1"
}

if (-not (Test-Path $venvPy)) {
    Write-Host "Creating virtual environment..."
    python -m venv (Join-Path $root ".venv")
    if (-not $?) { throw "venv creation failed" }
}

Write-Host "Installing Python dependencies..."
& $venvPy -m pip install -r (Join-Path $root "requirements.txt")
if (-not $?) { throw "pip install failed" }

$frontend = Join-Path $root "frontend"
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Node.js 18+ not found on PATH (needed once to build the frontend). Install from https://nodejs.org then re-run .\setup.ps1"
}
Push-Location $frontend
try {
    if (-not (Test-Path "node_modules")) {
        Write-Host "Installing frontend dependencies..."
        npm install
        if (-not $?) { throw "npm install failed" }
    }
    Write-Host "Building frontend..."
    npm run build
    if (-not $?) { throw "frontend build failed" }
} finally { Pop-Location }

Write-Host ""
Write-Host "Setup complete. Next steps:"
Write-Host "  1. Make sure Ollama is running and has a model:  ollama list"
Write-Host "     (none yet?  ollama pull llama3.2:3b  — any model works)"
Write-Host "  2. Start ParetoPilot:                          .\run.ps1"
Write-Host "  3. Optional: measure your models:             .venv\Scripts\python.exe benchmark.py --limit 8 --shots 0 --schema on"
