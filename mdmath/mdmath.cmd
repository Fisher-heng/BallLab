@echo off
rem mdmath launcher - uses the node.exe bundled in the same folder (self-contained, portable).
rem Usage: mdmath.cmd [file.md | directory]   (no args = usage page + md list of current dir)
rem Env: MDMATH_PORT=fixed port   MDMATH_NO_OPEN=1 = do not auto-open browser
start "" /min "%~dp0node.exe" "%~dp0mdmath.js" %*
