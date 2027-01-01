@echo off
setlocal
cd /d "%~dp0"
if not exist "src\ppe_ops.py" (
  echo Extract this update into your VisionOps V10 project folder first.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Expected the existing V10 camera environment in .venv
  pause
  exit /b 1
)
echo Follow the on-screen prompts alone for 34 seconds. Keep the background unchanged.
echo LEFT, RIGHT, leave the frame, then return to the CENTER.
echo Please wait for the comparison after the camera closes.
".venv\Scripts\python.exe" -m src.ppe_audit
pause
