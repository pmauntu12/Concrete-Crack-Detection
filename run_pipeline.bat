@echo off
setlocal
cd /d "%~dp0"
title Concrete Crack Detection - Full Pipeline

set "VENV_PY=%CD%\venv\Scripts\python.exe"
if not exist "%VENV_PY%" goto :missing_venv

echo ============================================================
echo   Running Concrete Crack Detection Pipeline - SDNET2018
echo   Default stage: initial - 3,000 images.
echo ============================================================
echo.

"%VENV_PY%" scripts/prepare_dataset.py --stage initial
if errorlevel 1 goto :error

"%VENV_PY%" scripts/split_dataset.py
if errorlevel 1 goto :error

"%VENV_PY%" scripts/extract_features.py
if errorlevel 1 goto :error

"%VENV_PY%" scripts/train_classifier.py
if errorlevel 1 goto :error

"%VENV_PY%" scripts/evaluate.py
if errorlevel 1 goto :error

echo.
echo Pipeline completed! Launching Tkinter Dashboard...
"%VENV_PY%" app.py
if errorlevel 1 goto :error
pause
exit /b 0

:missing_venv
echo [ERROR] Virtual environment not found. Please run setup_windows.bat first!
pause
exit /b 1

:error
echo.
echo [ERROR] Pipeline stopped because of an error above.
pause
exit /b 1
