@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
 echo 请安装 Python 3.11 或更新版本，并勾选 Add Python to PATH。
 pause
 exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 goto :error
".venv\Scripts\python.exe" -m pip install -r requirements-lock.txt
if errorlevel 1 goto :error
echo 安装完成。双击“启动程序.bat”即可。
pause
exit /b 0
:error
echo 安装失败，请检查 Python、网络及上面的错误信息。
pause
exit /b 1
