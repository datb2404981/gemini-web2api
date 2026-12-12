@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 (
        echo ERROR: Python 3.8+ not found. Please install Python from https://www.python.org/
        pause
        exit /b 1
    )
    echo [2/3] Installing dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if not exist "config.json" (
    echo [3/3] Creating config.json from config.example.json...
    copy /Y "config.example.json" "config.json" >nul
)

echo Starting gemini-web2api on http://127.0.0.1:8081/v1 ...
".venv\Scripts\python.exe" gemini_web2api.py %*
pause
