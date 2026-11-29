@echo off
cd /d "%~dp0"
if exist "BallLab.exe" (
  start "" "%~dp0BallLab.exe" --truth-tool
) else if exist ".venv\Scripts\python.exe" (
  start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py" --truth-tool
) else (
  echo BallLab.exe or .venv Python not found.
  pause
)
