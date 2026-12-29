@echo off
rem Starts the website and opens it in your browser once it is ready.
cd /d "%~dp0"
if not exist .venv\Scripts\uvicorn.exe (
  call setup.bat auto || exit /b 1
)
if not exist frontend\dist (
  pushd frontend
  call npm install
  call npm run build
  popd
)
start "" /b powershell -NoProfile -Command "foreach($i in 1..60){try{Invoke-WebRequest http://localhost:8000/api/config -UseBasicParsing|Out-Null;Start-Process http://localhost:8000;break}catch{Start-Sleep 1}}"
echo Keep this window open while you use the website. Close it to stop.
.venv\Scripts\python -m uvicorn methane.api:app --app-dir backend --port 8000
echo.
echo The website has stopped. If it never opened, port 8000 may already be in use.
pause