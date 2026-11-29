@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo 请先运行“安装依赖.bat”。
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m unittest discover -s tests -v
if errorlevel 1 goto :error
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --windowed --onedir --name BallLab --collect-data matplotlib main.py
if errorlevel 1 goto :error
".venv\Scripts\python.exe" tools\smoke_executable.py
if errorlevel 1 goto :error
".venv\Scripts\python.exe" tools\package_release.py
if errorlevel 1 goto :error
echo 打包完成：deliverables\BallLab-Windows.zip
echo 将整个压缩包发给同学。解压后运行 BallLab.exe，不要只发送 exe！
pause
exit /b 0
:error
echo 测试或打包失败，请查看上面的错误信息。
pause
exit /b 1
