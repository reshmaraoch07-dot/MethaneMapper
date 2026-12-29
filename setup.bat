@echo off
rem Run once on a new computer. Needs Python 3.11 from python.org and internet.
cd /d "%~dp0"
py -3.11 -m venv .venv || goto fail
.venv\Scripts\python -m pip install -r backend\requirements.txt || goto fail
echo.
echo Setup finished. Double-click start.bat to open the website.
if not "%1"=="auto" pause
exit /b 0
:fail
echo.
echo Setup failed. Check that Python 3.11 is installed and you are online, then try again.
pause
exit /b 1
