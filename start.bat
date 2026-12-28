@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
start "" http://127.0.0.1:5000
"%USERPROFILE%\.venvs\yolo-service\Scripts\python.exe" app.py
pause
