"""
Tests for output formatters.
"""

import json
import pytest
from pathlib import Path

from src.output.formatters import (
    TextFormatter,
    JsonFormatter,
    SrtFormatter,
    FormatterFactory,
    OutputWriter,
)
from src.transcriber.models import TranscriptionResult, Segment
from src.config.settings import OutputFormat


@pytest.fixture
def sample_result():
    """Create a sample transcription result for testing."""
    return TranscriptionResult(
        source_path=Path("test_audio.mp3"),
        text="Hello world. This is a test.",
        language="en",
        duration=10.5,
        segments=(
            Segment(start=0.0, end=2.0, text="Hello world."),
            Segment(start=2.5, end=5.0, text="This is a test."),
        )
    )


class TestTextFormatter:
    """Tests for TextFormatter."""
    
    def test_format_plain_text(self, sample_result):
        """Test plain text formatting."""
        formatter = TextFormatter()
        output = formatter.format(sample_result)
        
        assert output == "Hello world. This is a test."
    
    def test_extension(self):
        """Test file extension."""
        formatter = TextFormatter()
        assert formatter.extension == ".txt"


class TestJsonFormatter:
    """Tests for JsonFormatter."""
    
    def test_format_json(self, sample_result):
        """Test JSON formatting."""
        formatter = JsonFormatter()
        output = formatter.format(sample_result)
        
        data = json.loads(output)
        
        assert data["text"] == "Hello world. This is a test."
        assert data["language"] == "en"
        assert data["duration_seconds"] == 10.5
        assert len(data["segments"]) == 2
    
    def test_extension(self):
        """Test file extension."""
        formatter = JsonFormatter()
        assert formatter.extension == ".json"


class TestSrtFormatter:
    """Tests for SrtFormatter."""
    
    def test_format_srt(self, sample_result):
        """Test SRT formatting."""
        formatter = SrtFormatter()
        output = formatter.format(sample_result)
        
        # Check structure
        assert "1\n" in output
        assert "2\n" in output
        assert "00:00:00,000 --> 00:00:02,000" in output
        assert "Hello world." in output
        assert "This is a test." in output
    
    def test_extension(self):
        """Test file extension."""
        formatter = SrtFormatter()
        assert formatter.extension == ".srt"
    
    def test_format_without_segments(self):
        """Test SRT formatting when no segments available."""
        result = TranscriptionResult(
            source_path=Path("test.mp3"),
            text="Fallback text",
            language="en",
            duration=5.0,
            segments=()
        )
        
        formatter = SrtFormatter()
        output = formatter.format(result)
        
        assert "1\n" in output
        assert "Fallback text" in output


class TestFormatterFactory:
    """Tests for FormatterFactory."""
    
    def test_create_txt_formatter(self):
        """Test creating TXT formatter."""
        formatter = FormatterFactory.create(OutputFormat.TXT)
        assert isinstance(formatter, TextFormatter)
    
    def test_create_json_formatter(self):
        """Test creating JSON formatter."""
        formatter = FormatterFactory.create(OutputFormat.JSON)
        assert isinstance(formatter, JsonFormatter)
    
    def test_create_srt_formatter(self):
        """Test creating SRT formatter."""
        formatter = FormatterFactory.create(OutputFormat.SRT)
        assert isinstance(formatter, SrtFormatter)
    
    def test_get_supported_formats(self):
        """Test listing supported formats."""
        formats = FormatterFactory.get_supported_formats()
        
        assert "txt" in formats
        assert "json" in formats
        assert "srt" in formats


class TestOutputWriter:
    """Tests for OutputWriter."""
    
    def test_write_to_same_directory(self, tmp_path, sample_result):
        """Test writing output to same directory as input."""
        # Update source path to temp directory
        source = tmp_path / "test_audio.mp3"
        source.touch()
        
        result = TranscriptionResult(
            source_path=source,
            text=sample_result.text,
            language=sample_result.language,
            duration=sample_result.duration,
            segments=sample_result.segments
        )
        
        formatter = TextFormatter()
        writer = OutputWriter(formatter)
        
        output_path = writer.write(result)
        
        assert output_path == tmp_path / "test_audio.txt"
        assert output_path.exists()
        assert output_path.read_text() == sample_result.text
    
    def test_write_to_custom_directory(self, tmp_path, sample_result):
        """Test writing output to custom directory."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        formatter = TextFormatter()
        writer = OutputWriter(formatter, output_dir)
        
        output_path = writer.write(sample_result)
        
        assert output_path == output_dir / "test_audio.txt"
        assert output_path.exists()
    
    def test_write_raises_on_existing_file(self, tmp_path, sample_result):
        """Test error when output file exists and overwrite=False."""
        existing_file = tmp_path / "test_audio.txt"
        existing_file.write_text("existing content")
        
        result = TranscriptionResult(
            source_path=tmp_path / "test_audio.mp3",
            text=sample_result.text,
            language=sample_result.language,
            duration=sample_result.duration,
            segments=sample_result.segments
        )
        
        formatter = TextFormatter()
        writer = OutputWriter(formatter, tmp_path)
        
        with pytest.raises(FileExistsError):
            writer.write(result, overwrite=False)
    
    def test_write_overwrites_when_allowed(self, tmp_path, sample_result):
        """Test overwriting existing file when allowed."""
        existing_file = tmp_path / "test_audio.txt"
        existing_file.write_text("old content")
        
        result = TranscriptionResult(
            source_path=tmp_path / "test_audio.mp3",
            text="new content",
            language=sample_result.language,
            duration=sample_result.duration,
            segments=sample_result.segments
        )
        
        formatter = TextFormatter()
        writer = OutputWriter(formatter, tmp_path)
        
        output_path = writer.write(result, overwrite=True)
        
        assert output_path.read_text() == "new content"
