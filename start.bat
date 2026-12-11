@echo off
chcp 65001 >nul
cd /d "%~dp0"
title business card system
rem packaged by pack.ps1: Python and packages are included, nothing to install
if exist "python\python.exe" goto bundled
rem installed-N.ok: N goes up whenever requirements.txt changes, so an older install gets the new packages
if exist ".venv\installed-2.ok" goto run

echo install: First-time setup (or incomplete previous installation): Setting up Python environment and installing packages, which may take 3-10 minutes...
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt -c constraints.txt || goto fail
echo ok> ".venv\installed-2.ok"

:run
".venv\Scripts\python.exe" -m app
pause
exit /b 0

:bundled
"python\python.exe" -m app
pause
exit /b 0

:fail
echo.
echo install failed: Please ensure Python 3.11 is installed and the network is working properly, then double-click start.bat again.
pause
exit /b 1
