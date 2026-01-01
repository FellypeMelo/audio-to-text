"""
Data models for transcription results.

Immutable dataclasses following Clean Code principles.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    """A single segment of transcribed text with timing information."""
    
    start: float
    end: float
    text: str
    
    @property
    def duration(self) -> float:
        """Calculate segment duration in seconds."""
        return self.end - self.start
    
    def format_timestamp(self, time_seconds: float) -> str:
        """Format time in SRT format (HH:MM:SS,mmm)."""
        hours = int(time_seconds // 3600)
        minutes = int((time_seconds % 3600) // 60)
        seconds = int(time_seconds % 60)
        milliseconds = int((time_seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
    
    def to_srt_block(self, index: int) -> str:
        """Convert segment to SRT subtitle block."""
        return (
            f"{index}\n"
            f"{self.format_timestamp(self.start)} --> {self.format_timestamp(self.end)}\n"
            f"{self.text.strip()}\n"
        )


@dataclass(frozen=True)
class TranscriptionResult:
    """Complete transcription result for an audio file."""
    
    source_path: Path
    text: str
    language: str
    duration: float
    segments: tuple[Segment, ...] = field(default_factory=tuple)
    
    @property
    def word_count(self) -> int:
        """Count total words in transcription."""
        return len(self.text.split())
    
    @property
    def segment_count(self) -> int:
        """Count total segments."""
        return len(self.segments)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "source": str(self.source_path),
            "text": self.text,
            "language": self.language,
            "duration_seconds": self.duration,
            "word_count": self.word_count,
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text
                }
                for seg in self.segments
            ]
        }


@dataclass(frozen=True)
class AudioInfo:
    """Metadata about an audio file."""
    
    path: Path
    duration_seconds: float
    format: str
    channels: int
    sample_rate: int
    
    @property
    def duration_formatted(self) -> str:
        """Format duration as MM:SS."""
        minutes = int(self.duration_seconds // 60)
        seconds = int(self.duration_seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"
