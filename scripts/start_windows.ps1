# TextileGuard AI — Windows PowerShell Startup Script
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = "$Root\.venv\Scripts\python.exe"
$NodeDir = "$env:LOCALAPPDATA\Programs\nodejs"
if (Test-Path $NodeDir) { $env:PATH = "$NodeDir;$env:PATH" }

if (-not (Test-Path $Py)) {
    throw "Virtual environment not found. Run .\scripts\setup_windows.ps1 first."
}

Write-Host "Seeding database if needed..." -ForegroundColor Cyan
Push-Location "$Root\backend"
& $Py -m app.seed --demo-user
Pop-Location

Write-Host "Launching FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; `$env:PYTHONPATH='$Root;$Root\backend'; & '$Py' -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

Write-Host "Launching Vite React Frontend on http://localhost:5173 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "`$env:PATH='$NodeDir;' + `$env:PATH; cd '$Root\frontend'; npm.cmd run dev"

Write-Host ""
Write-Host "TextileGuard AI is starting!" -ForegroundColor Cyan
Write-Host "  Web UI:   http://localhost:5173"
Write-Host "  API Docs: http://127.0.0.1:8000/docs"
Write-Host "  Admin:    admin@textileguard.ai / AdminGuard2026!"
Write-Host "  Inspector:inspector@textileguard.ai / Inspector2026!"
