@echo off
REM Audio-to-Text Transcription Script
REM Usage: transcribe.bat [audio_files...] [options]

cd /d "%~dp0"

REM Check for virtual environment
if not exist "venv\Scripts\activate.bat" (
    echo X Virtual environment not found.
    echo Run: python -m venv venv ^&^& pip install -r requirements.txt
    exit /b 1
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Show help if no arguments
if "%~1"=="" (
    echo.
    echo  Audio-to-Text Transcription
    echo.
    echo Usage:
    echo   transcribe.bat ^<audio_files...^> [options]
    echo.
    echo Examples:
    echo   transcribe.bat input\*.mp3                    # Transcribe all MP3s
    echo   transcribe.bat audio.mp3 --format srt         # Output as subtitles
    echo   transcribe.bat audio.mp3 --model small        # Use smaller/faster model
    echo   transcribe.bat audio.mp3 --language pt        # Force Portuguese
    echo.
    echo Models:
    echo   --model small   (~2.5GB VRAM, ~93%% accuracy, faster)
    echo   --model medium  (~5GB VRAM, ~95%% accuracy, default)
    echo.
    echo Run 'python -m src.main info' to see system info
    exit /b 0
)

REM Run transcription
python -m src.main transcribe %*
