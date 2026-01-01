"""
Audio file processor.

Handles audio file validation, metadata extraction using ffprobe.
Compatible with Python 3.13+ (no pydub/audioop dependency).
"""

import json
import subprocess
from pathlib import Path
from typing import Generator

from src.config.settings import SUPPORTED_AUDIO_FORMATS
from src.transcriber.models import AudioInfo


class AudioProcessingError(Exception):
    """Raised when audio processing fails."""
    pass


class AudioProcessor:
    """Handles audio file operations using ffprobe."""
    
    def __init__(self):
        """Initialize the audio processor."""
        self._supported_formats = SUPPORTED_AUDIO_FORMATS
        self._verify_ffprobe()
    
    def _verify_ffprobe(self) -> None:
        """Verify ffprobe is available."""
        try:
            subprocess.run(
                ["ffprobe", "-version"],
                capture_output=True,
                check=True
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise AudioProcessingError(
                "ffprobe not found. Please install FFmpeg: "
                "https://ffmpeg.org/download.html"
            )
    
    def is_supported(self, file_path: Path) -> bool:
        """Check if the audio format is supported."""
        return file_path.suffix.lower() in self._supported_formats
    
    def get_audio_info(self, file_path: Path) -> AudioInfo:
        """
        Extract metadata from an audio file using ffprobe.
        
        Args:
            file_path: Path to the audio file.
            
        Returns:
            AudioInfo with file metadata.
            
        Raises:
            AudioProcessingError: If file cannot be read.
        """
        self._validate_file(file_path)
        
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v", "quiet",
                    "-print_format", "json",
                    "-show_format",
                    "-show_streams",
                    str(file_path)
                ],
                capture_output=True,
                text=True,
                check=True
            )
            
            probe_data = json.loads(result.stdout)
            format_info = probe_data.get("format", {})
            
            # Find audio stream
            audio_stream = None
            for stream in probe_data.get("streams", []):
                if stream.get("codec_type") == "audio":
                    audio_stream = stream
                    break
            
            if audio_stream is None:
                raise AudioProcessingError(f"No audio stream found in '{file_path}'")
            
            return AudioInfo(
                path=file_path,
                duration_seconds=float(format_info.get("duration", 0)),
                format=file_path.suffix.lower().lstrip("."),
                channels=int(audio_stream.get("channels", 1)),
                sample_rate=int(audio_stream.get("sample_rate", 44100))
            )
            
        except subprocess.CalledProcessError as e:
            raise AudioProcessingError(
                f"ffprobe failed for '{file_path}': {e.stderr}"
            ) from e
        except json.JSONDecodeError as e:
            raise AudioProcessingError(
                f"Failed to parse ffprobe output for '{file_path}': {e}"
            ) from e
        except (KeyError, ValueError) as e:
            raise AudioProcessingError(
                f"Failed to extract audio info from '{file_path}': {e}"
            ) from e
    
    def validate_files(self, file_paths: list[Path]) -> list[Path]:
        """
        Validate a list of audio files.
        
        Args:
            file_paths: List of paths to validate.
            
        Returns:
            List of valid audio file paths.
            
        Raises:
            AudioProcessingError: If no valid files found.
        """
        valid_files = []
        
        for path in file_paths:
            if path.is_file() and self.is_supported(path):
                valid_files.append(path)
        
        if not valid_files:
            raise AudioProcessingError(
                "No valid audio files found. "
                f"Supported formats: {', '.join(self._supported_formats)}"
            )
        
        return valid_files
    
    def discover_audio_files(self, directory: Path) -> Generator[Path, None, None]:
        """
        Discover all audio files in a directory.
        
        Args:
            directory: Directory to search.
            
        Yields:
            Paths to audio files.
        """
        if not directory.is_dir():
            raise AudioProcessingError(f"'{directory}' is not a valid directory")
        
        for ext in self._supported_formats:
            yield from directory.glob(f"*{ext}")
            yield from directory.glob(f"*{ext.upper()}")
    
    def _validate_file(self, file_path: Path) -> None:
        """Validate that a file exists and is supported."""
        if not file_path.exists():
            raise AudioProcessingError(f"File not found: '{file_path}'")
        
        if not file_path.is_file():
            raise AudioProcessingError(f"Not a file: '{file_path}'")
        
        if not self.is_supported(file_path):
            raise AudioProcessingError(
                f"Unsupported format: '{file_path.suffix}'. "
                f"Supported: {', '.join(self._supported_formats)}"
            )
