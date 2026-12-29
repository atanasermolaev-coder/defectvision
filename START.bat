@echo off
cd /d "%~dp0"
where python >nul 2>&1 || (echo Install Python 3.11 or newer and enable Add python.exe to PATH. & pause & exit /b 1)
python -c "import cv2,numpy,torch" >nul 2>&1
if not errorlevel 1 goto systempython
if exist ".venv\Scripts\python.exe" goto checkvenv
python -m venv .venv
if errorlevel 1 goto failed
:checkvenv
".venv\Scripts\python.exe" -c "import cv2,numpy,torch" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0
:systempython
python app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. See the message above.
pause
exit /b 1
