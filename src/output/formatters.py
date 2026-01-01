"""
Output formatters for transcription results.

Supports multiple output formats: TXT, JSON, SRT.
"""

import json
from abc import ABC, abstractmethod
from pathlib import Path

from src.config.settings import OutputFormat
from src.transcriber.models import TranscriptionResult


class OutputFormatter(ABC):
    """Abstract base class for output formatters."""
    
    @property
    @abstractmethod
    def extension(self) -> str:
        """File extension for this format."""
        pass
    
    @abstractmethod
    def format(self, result: TranscriptionResult) -> str:
        """
        Format the transcription result.
        
        Args:
            result: The transcription result to format.
            
        Returns:
            Formatted string output.
        """
        pass


class TextFormatter(OutputFormatter):
    """Plain text output formatter."""
    
    @property
    def extension(self) -> str:
        return ".txt"
    
    def format(self, result: TranscriptionResult) -> str:
        """Format as plain text."""
        return result.text


class JsonFormatter(OutputFormatter):
    """JSON output formatter with full metadata."""
    
    @property
    def extension(self) -> str:
        return ".json"
    
    def format(self, result: TranscriptionResult) -> str:
        """Format as JSON with timestamps and metadata."""
        return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)


class SrtFormatter(OutputFormatter):
    """SRT subtitle format formatter."""
    
    @property
    def extension(self) -> str:
        return ".srt"
    
    def format(self, result: TranscriptionResult) -> str:
        """Format as SRT subtitles."""
        if not result.segments:
            # Fallback for results without segments
            return f"1\n00:00:00,000 --> 00:00:10,000\n{result.text}\n"
        
        blocks = [
            segment.to_srt_block(index)
            for index, segment in enumerate(result.segments, 1)
        ]
        return "\n".join(blocks)


class FormatterFactory:
    """Factory for creating output formatters."""
    
    _formatters = {
        OutputFormat.TXT: TextFormatter,
        OutputFormat.JSON: JsonFormatter,
        OutputFormat.SRT: SrtFormatter,
    }
    
    @classmethod
    def create(cls, output_format: OutputFormat) -> OutputFormatter:
        """
        Create a formatter for the specified format.
        
        Args:
            output_format: The desired output format.
            
        Returns:
            An OutputFormatter instance.
        """
        formatter_class = cls._formatters.get(output_format)
        if formatter_class is None:
            raise ValueError(f"Unsupported output format: {output_format}")
        return formatter_class()
    
    @classmethod
    def get_supported_formats(cls) -> list[str]:
        """Get list of supported format names."""
        return [fmt.value for fmt in cls._formatters.keys()]


class OutputWriter:
    """Handles writing transcription results to files."""
    
    def __init__(self, formatter: OutputFormatter, output_dir: Path | None = None):
        """
        Initialize the output writer.
        
        Args:
            formatter: The formatter to use.
            output_dir: Output directory. None = same as input file.
        """
        self._formatter = formatter
        self._output_dir = output_dir
    
    def write(self, result: TranscriptionResult, overwrite: bool = False) -> Path:
        """
        Write transcription result to file.
        
        Args:
            result: The transcription result to write.
            overwrite: Whether to overwrite existing files.
            
        Returns:
            Path to the written file.
        """
        output_path = self._get_output_path(result.source_path)
        
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output file already exists: '{output_path}'. "
                "Use --overwrite to replace."
            )
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Format and write
        content = self._formatter.format(result)
        output_path.write_text(content, encoding="utf-8")
        
        return output_path
    
    def _get_output_path(self, source_path: Path) -> Path:
        """Calculate the output file path."""
        stem = source_path.stem
        extension = self._formatter.extension
        
        if self._output_dir:
            return self._output_dir / f"{stem}{extension}"
        return source_path.with_suffix(extension)
