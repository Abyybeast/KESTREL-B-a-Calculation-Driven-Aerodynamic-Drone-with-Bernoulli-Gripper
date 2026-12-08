@echo off
chcp 65001 >nul
cd /d "%~dp0"
copy /y kestrel_demo.txt kestrel_demo.py >nul
python kestrel_demo.py --otomatis %*
echo.
pause
