@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Open the existing VisionOps folder with your working .venv first.
  echo Copy Start-V12.cmd and visionops_live next to src and outputs.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m visionops_live %*
if errorlevel 1 (
  echo VisionOps V12 stopped. See the error above.
  pause
  exit /b 1
)
