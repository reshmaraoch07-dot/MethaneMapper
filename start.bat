@echo off
rem Starts the website at http://localhost:8000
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
start "" http://localhost:8000
.venv\Scripts\python -m uvicorn methane.api:app --app-dir backend --port 8000
