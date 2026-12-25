@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python environment, this happens once...
    py -3.12 -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
)

".venv\Scripts\python.exe" -c "import cv2, numpy, PIL, PySide6.QtWidgets" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Failed to install dependencies. Copy the text above and send it.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" editor.py

if errorlevel 1 (
    echo.
    echo The editor stopped with an error. Copy the text above and send it.
    pause
)
