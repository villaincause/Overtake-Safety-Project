@echo off
title Overtake Safety - Webcam
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Please double-click 1_SETUP.bat first.
    pause
    exit /b 1
)

if not exist "models\best.pt" (
    echo models\best.pt is missing. Make sure the whole "models" folder was copied.
    pause
    exit /b 1
)

if not exist "realtime.py" (
    echo realtime.py is missing from this folder.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
echo Starting webcam... The first start can take 10-30 seconds.
echo Click the video window and press Q to stop.
echo.

python realtime.py --source 0

echo.
echo Finished.
pause