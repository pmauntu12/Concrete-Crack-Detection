@echo off
setlocal
cd /d "%~dp0"
title Concrete Crack Detection - Windows 11 Setup

echo ============================================================
echo   Concrete Crack Detection - Windows 11 Setup (Python 3.13)
echo ============================================================
echo Working folder: %CD%
echo.

set "PYTHON_CMD="

py -3.13 --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3.13"
    goto :python_found
)

py -3 --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3"
    goto :python_found
)

python --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=python"
    goto :python_found
)

echo [ERROR] Python was not found in PATH.
echo Please install Python 3.13.15 64-bit from python.org and check "Add Python to PATH".
goto :fail

:python_found
echo Using Python command: %PYTHON_CMD%
%PYTHON_CMD% -c "import sys, platform; print('Version:', sys.version.split()[0], '| Arch:', platform.architecture()[0])"
if errorlevel 1 goto :fail
echo.

if exist "venv\Scripts\python.exe" goto :venv_ready
echo [1/5] Creating virtual environment in .\venv ...
%PYTHON_CMD% -m venv venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    goto :fail
)

:venv_ready
echo [1/5] Virtual environment ready: %CD%\venv
set "VENV_PY=%CD%\venv\Scripts\python.exe"

echo [2/5] Upgrading pip, setuptools, and wheel ...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :fail

echo [3/5] Installing CPU-only PyTorch for Python 3.13 ...
"%VENV_PY%" -m pip install "torch>=2.6.0" "torchvision>=0.21.0" "torchaudio>=2.6.0" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch CPU build. Check your internet connection.
    goto :fail
)

echo [4/5] Installing OpenCV, Scikit-learn, scikit-image, ReportLab, and remaining packages ...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install packages from requirements.txt.
    goto :fail
)

echo [5/5] Verifying installation ...
"%VENV_PY%" -c "import sys, torch, cv2, sklearn, skimage, PIL, reportlab, tkinter; print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('All libraries imported successfully!')"
if errorlevel 1 (
    echo [ERROR] Library verification failed.
    goto :fail
)

echo.
echo ============================================================
echo   SETUP COMPLETE!
echo   Next steps:
echo   1. To test right now without SDNET2018, double-click: run_demo.bat
echo   2. Or extract SDNET2018 folders D, P, W into dataset\raw\SDNET2018\
echo      and double-click: run_pipeline.bat
echo ============================================================
pause
exit /b 0

:fail
echo.
echo ============================================================
echo   Setup stopped because of an error above.
echo ============================================================
pause
exit /b 1
