"""
Application settings and configuration.

Centralized configuration following Clean Code principles.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class ModelSize(Enum):
    """Available Whisper model sizes."""
    
    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large-v3"
    
    @property
    def vram_required_gb(self) -> float:
        """Approximate VRAM required for the model."""
        return {
            ModelSize.TINY: 1.0,
            ModelSize.BASE: 1.5,
            ModelSize.SMALL: 2.5,
            ModelSize.MEDIUM: 5.0,
            ModelSize.LARGE: 10.0,
        }[self]


class OutputFormat(Enum):
    """Supported output formats."""
    
    TXT = "txt"
    JSON = "json"
    SRT = "srt"


class ComputeDevice(Enum):
    """Compute device options."""
    
    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"


@dataclass
class TranscriptionSettings:
    """Settings for transcription engine."""
    
    model_size: ModelSize = ModelSize.MEDIUM
    device: ComputeDevice = ComputeDevice.AUTO
    language: str | None = None  # None = auto-detect
    beam_size: int = 5
    best_of: int = 5
    temperature: float = 0.0
    vad_filter: bool = True  # Voice Activity Detection for better accuracy
    word_timestamps: bool = True
    
    def get_compute_type(self) -> str:
        """Get optimal compute type based on device."""
        if self.device == ComputeDevice.CPU:
            return "int8"
        return "float16"  # CUDA default


@dataclass
class AppSettings:
    """Global application settings."""
    
    transcription: TranscriptionSettings
    output_format: OutputFormat = OutputFormat.TXT
    output_dir: Path | None = None  # None = same directory as input
    overwrite_existing: bool = False
    verbose: bool = False


# Default settings optimized for 6GB VRAM
DEFAULT_SETTINGS = AppSettings(
    transcription=TranscriptionSettings(
        model_size=ModelSize.MEDIUM,
        device=ComputeDevice.AUTO,
    )
)


# Supported audio formats
SUPPORTED_AUDIO_FORMATS = {
    ".mp3", ".wav", ".m4a", ".flac", 
    ".ogg", ".wma", ".aac", ".opus",
    ".webm", ".mp4"  # Video with audio
}
