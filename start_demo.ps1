<#
.SYNOPSIS
  Queue & Parking Analytics Studio - Launch Script (Windows 11 PowerShell)
.DESCRIPTION
  Verifies core ML integrity, then starts both the FastAPI backend (port 8000)
  and Next.js 16 frontend (port 3000). Handles clean termination on Ctrl+C.
#>

$ErrorActionPreference = "Stop"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Queue & Parking Analytics Studio - Launcher (Windows 11)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify Core Repository & Models
Write-Host "`n[1/3] Verifying core ML repository and frozen v3.1 models..." -ForegroundColor Yellow
python scripts/verify_colab_core.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Core verification failed! Aborting startup." -ForegroundColor Red
    exit 1
}
Write-Host "[PASS] Core integrity and model weights confirmed." -ForegroundColor Green

# 2. Start FastAPI Backend (Port 8000)
Write-Host "`n[2/3] Starting FastAPI backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
$backendProc = Start-Process `
    -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory "$PSScriptRoot\backend" `
    -PassThru

# 3. Start Next.js 16 Frontend (Port 3000)
Write-Host "`n[3/3] Starting Next.js 16 frontend on http://localhost:3000..." -ForegroundColor Yellow
$npmCmd = if (Get-Command npm.cmd -ErrorAction SilentlyContinue) { "npm.cmd" } else { "npm" }
$frontendProc = Start-Process `
    -FilePath $npmCmd `
    -ArgumentList "run", "dev", "--", "--port", "3000" `
    -WorkingDirectory "$PSScriptRoot\frontend" `
    -PassThru

# Register Exit Handlers for Clean Shutdown
$cleanup = {
    Write-Host "`n`nShutting down Studio servers..." -ForegroundColor Yellow
    if ($backendProc -and !$backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($frontendProc -and !$frontendProc.HasExited) {
        # Terminate npm and its child node processes
        taskkill /PID $frontendProc.Id /T /F 2>$null
    }
    Write-Host "All servers stopped. Goodbye!" -ForegroundColor Green
}

try {
    Write-Host "`n============================================================" -ForegroundColor Green
    Write-Host " Queue & Parking Analytics Studio is running!" -ForegroundColor Green
    Write-Host "   Frontend Studio : http://localhost:3000" -ForegroundColor Cyan
    Write-Host "   Backend REST API: http://127.0.0.1:8000" -ForegroundColor Cyan
    Write-Host "   Swagger Docs    : http://127.0.0.1:8000/docs" -ForegroundColor Cyan
    Write-Host " Press Ctrl+C in this window to stop both servers." -ForegroundColor White
    Write-Host "============================================================" -ForegroundColor Green

    # Wait for either process to exit or Ctrl+C
    while (!$backendProc.HasExited -and !$frontendProc.HasExited) {
        Start-Sleep -Seconds 1
    }
}
finally {
    & $cleanup
}
