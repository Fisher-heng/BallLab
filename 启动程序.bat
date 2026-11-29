@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if exist "dist\BallLab\BallLab.exe" (
  start "" "dist\BallLab\BallLab.exe"
  exit /b
)
if not exist ".venv\Scripts\python.exe" (
  echo 请先运行“安装依赖.bat”，或使用已经打包的 BallLab 文件夹。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
