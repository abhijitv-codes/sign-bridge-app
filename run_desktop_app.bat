@echo off
title Sign Bridge App - Desktop Application
cd /d "%~dp0"
echo ========================================================
echo   Launching Sign Bridge App Native Desktop Application...
echo ========================================================
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe desktop_app.py
) else (
    python desktop_app.py
)
pause
