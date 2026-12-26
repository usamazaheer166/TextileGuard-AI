# TextileGuard AI — Windows PowerShell First-Time Setup Script
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== TextileGuard AI — Windows Setup ===" -ForegroundColor Cyan

# Locate Python
$Python = (Get-Command python -ErrorAction SilentlyContinue | Where-Object { $_.Source -notlike "*WindowsApps*" } | Select-Object -First 1).Source
if (-not $Python) {
    $cand = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    if (Test-Path $cand) { $Python = $cand }
}
if (-not $Python) { throw "Python 3.10+ not found. Please install Python 3.12." }

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Yellow
    & $Python -m venv .venv
}

Write-Host "Installing Python dependencies..." -ForegroundColor Yellow
& ".\.venv\Scripts\python.exe" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision -r requirements.txt

Write-Host "Running database migrations & seeding demo accounts..." -ForegroundColor Yellow
Push-Location backend
& "$Root\.venv\Scripts\python.exe" -m alembic upgrade head
& "$Root\.venv\Scripts\python.exe" -m app.seed --demo-user
Pop-Location

Write-Host "Installing frontend Node dependencies..." -ForegroundColor Yellow
$NodeDir = "$env:LOCALAPPDATA\Programs\nodejs"
if (Test-Path $NodeDir) { $env:PATH = "$NodeDir;$env:PATH" }
Push-Location frontend
npm.cmd install --no-audit --no-fund
npm.cmd run build
Pop-Location

Write-Host "Setup complete! Run .\scripts\start_windows.ps1 to launch TextileGuard AI." -ForegroundColor Green
