@echo off
cd /d "%~dp0code"
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:8000'"
python manual_review_app.py
echo.
echo Manual review server stopped. Press any key to close this window.
pause >nul
