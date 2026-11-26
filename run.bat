@echo off
REM Pakistani Law Assistant - Setup and Run Script

echo.
echo ========================================
echo Pakistani Law Assistant - Setup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.9+ from https://www.python.org/
    pause
    exit /b 1
)

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo.

REM Install requirements
echo Installing dependencies (this may take a few minutes)...
pip install -r requirements.txt
echo.

REM Check for model file
echo.
echo ========================================
echo MODEL SETUP
echo ========================================
echo.

if not exist "models" (
    mkdir models
    echo Created 'models' folder
)

if not exist "models\*.gguf" (
    echo.
    echo WARNING: No GGUF model found in 'models' folder!
    echo.
    echo Please download the Qwen 2.5 1.5B GGUF model from:
    echo https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF
    echo.
    echo And place the .gguf file in the 'models' folder
    echo.
    echo After downloading the model, run this script again or run:
    echo    streamlit run app.py
    echo.
) else (
    echo ✓ Model file found!
)

echo.
echo ========================================
echo Starting Pakistani Law Assistant...
echo ========================================
echo.

REM Run Streamlit app
streamlit run app.py

pause
