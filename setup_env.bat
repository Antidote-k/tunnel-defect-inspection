@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.10-3.13 and enable "Add python.exe to PATH".
    pause
    exit /b 1
)
if not exist venv python -m venv venv
echo Installing CPU PyTorch wheels first (avoids CUDA wheel bloat on CPU machines)...
venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :fail
venv\Scripts\python.exe -c "import torch, torchvision, ultralytics, flask, cv2, numpy, yaml, PIL; print('ALL_IMPORTS_OK')"
if errorlevel 1 goto :fail
if not exist cv_detector\weights\classifier_best.pt (
    echo Downloading CV inference weights (~48 MB) from GitHub Release...
    venv\Scripts\python.exe scripts\download_cv_weights.py
    if errorlevel 1 goto :fail
)
echo Setup complete. Run run_webapp.bat to start http://127.0.0.1:8080
pause
exit /b 0
:fail
echo Setup failed. Check network connectivity and re-run this script.
pause
exit /b 1
