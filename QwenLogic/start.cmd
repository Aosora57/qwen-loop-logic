@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 goto python
uv run --no-project --offline --python 3.12 python -X utf8 localdemo.py --open
if not errorlevel 1 exit /b 0
:python
python -X utf8 localdemo.py --open
if errorlevel 1 pause
