@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run_v11.py %*
) else (
  python run_v11.py %*
)
if errorlevel 1 (
  echo Check the error above. Python 3.11 or newer is required.
  pause
  exit /b 1
)
