@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0register.ps1" -Uninstall
if errorlevel 1 pause
