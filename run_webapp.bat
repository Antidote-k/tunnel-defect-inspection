@echo off
setlocal
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
    echo Environment not found. Run setup_env.bat first.
    pause
    exit /b 1
)
if "%PORT%"=="" set PORT=8080
if "%HOST%"=="" set HOST=127.0.0.1
echo Starting server on http://localhost:%PORT% (bound to %HOST%)...
start "" cmd /c "timeout /t 6 >nul && start http://127.0.0.1:%PORT%"
venv\Scripts\python.exe webapp\app.py --host %HOST% --port %PORT%
pause
