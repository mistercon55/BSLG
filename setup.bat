@echo off
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.11+ not found in PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

echo Installing dependencies from requirements.txt ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo Setup complete!
echo Make sure models\ (Demucs, rhythm_gru.pt, next_note.pt, phrase_bank.pkl.gz)
echo and bin\ffmpeg.exe are extracted into this folder from the GitHub Release assets.
echo Then run run.bat to start BSLG Standalone.
pause
