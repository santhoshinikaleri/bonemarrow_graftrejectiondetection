@echo off
REM Start the GraftGuard AI web application
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
if not exist artifacts\deploy.json (
  echo Models are not trained yet. Running training first...
  python -m ml.train || exit /b 1
)
start "" http://127.0.0.1:5000
python app.py
