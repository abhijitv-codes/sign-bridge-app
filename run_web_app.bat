@echo off
title Sign Bridge App - Web Application Server
cd /d "%~dp0"
echo ========================================================
echo   Starting Sign Bridge App Web Application Server...
echo   Open in browser: http://127.0.0.1:5000/
echo ========================================================
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe app.py
) else (
    python app.py
)
pause
