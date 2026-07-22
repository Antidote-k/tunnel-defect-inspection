@echo off
chcp 65001 >nul
cd /d "F:\揭榜挂帅"

echo === 地铁病害智能巡检系统环境初始化 ===

REM 使用已验证可用的受管默认环境（Python 3.13.14 + torch 2.13.0+cpu）
REM 该环境已实测可正常加载 TDDNet / TLCNet 并运行 Web 服务，请勿改用 base 解释器
REM （versions\3.13.12 下的 torch 安装曾出现 segfault，已被弃用）
set PY="C:\Users\ASUS\.workbuddy\binaries\python\envs\default\Scripts\python.exe"

echo 使用 Python: %PY%
echo 安装依赖到受管默认环境...
%PY% -m pip install -r requirements.txt

echo.
echo 安装完成。运行 run_webapp.bat 启动系统。
pause
