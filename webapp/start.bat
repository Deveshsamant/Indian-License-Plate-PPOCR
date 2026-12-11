@echo off
rem One-click start: creates a virtual environment, installs dependencies, downloads models, opens the browser.
cd /d "%~dp0"
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv || goto :err
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || goto :err
)
.venv\Scripts\python download_models.py || goto :err
set LPR_OPEN_BROWSER=1
.venv\Scripts\python app.py
goto :eof
:err
echo.
echo Something went wrong - see the messages above.
pause
