@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Finish Room - setup

echo ==========================================================
echo   Finish Room - setup
echo ==========================================================
echo.

rem ---- 1. Python -------------------------------------------------------
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH.
    echo         Install Python 3.10 or newer from python.org and re-run this.
    pause
    exit /b 1
)

rem ---- 2. virtual environment -----------------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo Creating .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create the virtual environment.
        pause
        exit /b 1
    )
)
set "PY=.venv\Scripts\python.exe"
set "PYTHONNOUSERSITE=1"

rem ---- 3. dependencies -------------------------------------------------
echo.
echo Installing dependencies ...
"%PY%" -m pip install --upgrade pip >nul

rem With an NVIDIA GPU, always the CUDA build of torch (cu128 also covers RTX 50xx).
rem It goes in first, so requirements.txt does not pull the CPU build from PyPI.
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU found: torch is installed as the CPU build.
    goto deps
)
echo NVIDIA GPU found: installing the CUDA build of torch ...
rem pip would keep a CPU build with a higher version number, so remove it first.
"%PY%" -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)" >nul 2>&1
if errorlevel 1 "%PY%" -m pip uninstall -y torch torchvision >nul 2>&1
"%PY%" -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [ERROR] Could not install the CUDA build of torch.
    pause
    exit /b 1
)

:deps
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency install failed.
    pause
    exit /b 1
)

where nvidia-smi >nul 2>&1
if errorlevel 1 goto engine
"%PY%" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] This machine has an NVIDIA GPU, but torch cannot use it. Update the NVIDIA driver and run setup.bat again.
    pause
    exit /b 1
)
echo CUDA is working.

:engine

rem ---- 4. crop engine + LUTs ------------------------------------------
echo.
echo Fetching the crop engine and LUTs ...
"%PY%" fetch_deps.py
if errorlevel 1 (
    echo [ERROR] Could not fetch runner_suite_core.py -- check your internet connection.
    pause
    exit /b 1
)

rem ---- 5. config -------------------------------------------------------
if not exist "settings_merged.json" (
    echo Creating settings_merged.json from the example ...
    copy "settings_merged.example.json" "settings_merged.json" >nul
)

echo.
echo ==========================================================
echo   Done. Edit settings_merged.json if you need to, then
echo   run:  run.bat
echo ==========================================================
pause
