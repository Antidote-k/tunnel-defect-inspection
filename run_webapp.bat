@echo off
chcp 65001 >nul
cd /d "F:\揭榜挂帅"

set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
set PORT=8080

REM 使用默认虚拟环境（或项目独立环境）
set PY="C:\Users\ASUS\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set PY=".venv\Scripts\python.exe"

%PY% webapp\app.py
pause
