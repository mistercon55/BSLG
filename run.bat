@echo off
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONPATH=

if exist "%~dp0runtime\python.exe" (
    "%~dp0runtime\python.exe" -s app.py
) else if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -s app.py
) else (
    python app.py
)

if errorlevel 1 pause
