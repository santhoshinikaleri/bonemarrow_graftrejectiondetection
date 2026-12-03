@echo off
REM Train and evaluate all GraftGuard AI models (add --quick for a fast smoke test)
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
python -m ml.train %*
pause
