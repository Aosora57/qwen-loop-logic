@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 goto fallback
uv run --no-project --offline --python 3.12 python -X utf8 serve.py --open
if not errorlevel 1 exit /b 0
:fallback
python -X utf8 serve.py --open
if errorlevel 1 pause
