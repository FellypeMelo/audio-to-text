#!/bin/bash
# Audio-to-Text Transcription Script
# Usage: ./transcribe.sh [audio_files...] [options]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    
    # Fix for cuDNN/CUDA libraries installed via pip
    export LD_LIBRARY_PATH=$(find venv/lib/python*/site-packages/nvidia -name "lib" -type d 2>/dev/null | paste -sd ":" -):$LD_LIBRARY_PATH
else
    echo "❌ Virtual environment not found. Run: python -m venv venv && pip install -r requirements.txt"
    exit 1
fi

# Default to input folder if no files specified
if [ $# -eq 0 ]; then
    echo "🎙️ Audio-to-Text Transcription"
    echo ""
    echo "Usage:"
    echo "  ./transcribe.sh <audio_files...> [options]"
    echo ""
    echo "Examples:"
    echo "  ./transcribe.sh input/*.mp3                    # Transcribe all MP3s in input/"
    echo "  ./transcribe.sh audio.mp3 --format srt         # Output as subtitles"
    echo "  ./transcribe.sh audio.mp3 --model small        # Use smaller/faster model"
    echo "  ./transcribe.sh audio.mp3 --language pt        # Force Portuguese"
    echo ""
    echo "Models:"
    echo "  --model small   (~2.5GB VRAM, ~93% accuracy, faster)"
    echo "  --model medium  (~5GB VRAM, ~95% accuracy, default)"
    echo ""
    echo "Run 'python -m src.main info' to see system info"
    exit 0
fi

# Run transcription
python -m src.main transcribe "$@"
