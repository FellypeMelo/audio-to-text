"""
Tests for the transcription engine.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.transcriber.models import Segment, TranscriptionResult, AudioInfo
from src.transcriber.engine import TranscriptionEngine, TranscriptionError
from src.config.settings import TranscriptionSettings, ModelSize, ComputeDevice


class TestSegment:
    """Tests for Segment dataclass."""
    
    def test_duration_calculation(self):
        """Test segment duration is calculated correctly."""
        segment = Segment(start=1.0, end=5.5, text="Hello world")
        assert segment.duration == 4.5
    
    def test_timestamp_formatting(self):
        """Test SRT timestamp formatting."""
        segment = Segment(start=0.0, end=1.0, text="Test")
        
        # Test various timestamps
        assert segment.format_timestamp(0.0) == "00:00:00,000"
        assert segment.format_timestamp(61.5) == "00:01:01,500"
        assert segment.format_timestamp(3661.123) == "01:01:01,123"
    
    def test_srt_block_generation(self):
        """Test SRT block generation."""
        segment = Segment(start=1.0, end=3.5, text="Hello world")
        srt = segment.to_srt_block(1)
        
        assert "1\n" in srt
        assert "00:00:01,000 --> 00:00:03,500" in srt
        assert "Hello world" in srt


class TestTranscriptionResult:
    """Tests for TranscriptionResult dataclass."""
    
    def test_word_count(self):
        """Test word counting."""
        result = TranscriptionResult(
            source_path=Path("test.mp3"),
            text="Hello world, this is a test",
            language="en",
            duration=10.0,
            segments=()
        )
        assert result.word_count == 6
    
    def test_to_dict(self):
        """Test dictionary serialization."""
        result = TranscriptionResult(
            source_path=Path("test.mp3"),
            text="Hello",
            language="en",
            duration=5.0,
            segments=(Segment(start=0.0, end=1.0, text="Hello"),)
        )
        
        data = result.to_dict()
        
        assert data["text"] == "Hello"
        assert data["language"] == "en"
        assert data["duration_seconds"] == 5.0
        assert len(data["segments"]) == 1


class TestTranscriptionSettings:
    """Tests for TranscriptionSettings."""
    
    def test_default_settings(self):
        """Test default settings values."""
        settings = TranscriptionSettings()
        
        assert settings.model_size == ModelSize.MEDIUM
        assert settings.device == ComputeDevice.AUTO
        assert settings.language is None
        assert settings.vad_filter is True
    
    def test_compute_type_cpu(self):
        """Test compute type for CPU."""
        settings = TranscriptionSettings(device=ComputeDevice.CPU)
        assert settings.get_compute_type() == "int8"
    
    def test_compute_type_cuda(self):
        """Test compute type for CUDA."""
        settings = TranscriptionSettings(device=ComputeDevice.CUDA)
        assert settings.get_compute_type() == "float16"


class TestTranscriptionEngine:
    """Tests for TranscriptionEngine."""
    
    def test_initialization(self):
        """Test engine initialization with settings."""
        settings = TranscriptionSettings(model_size=ModelSize.SMALL)
        engine = TranscriptionEngine(settings)
        
        assert engine._settings.model_size == ModelSize.SMALL
    
    def test_get_model_info(self):
        """Test model info retrieval."""
        settings = TranscriptionSettings(model_size=ModelSize.MEDIUM)
        engine = TranscriptionEngine(settings)
        
        info = engine.get_model_info()
        
        assert info["model_size"] == "medium"
        assert "device" in info
        assert "compute_type" in info
    
    @patch("src.transcriber.engine.WhisperModel")
    def test_transcribe_success(self, mock_whisper):
        """Test successful transcription."""
        # Mock the model and transcription
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model
        
        # Mock segment
        mock_segment = MagicMock()
        mock_segment.start = 0.0
        mock_segment.end = 2.0
        mock_segment.text = "Hello world"
        
        # Mock info
        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.duration = 2.0
        
        mock_model.transcribe.return_value = ([mock_segment], mock_info)
        
        # Run test
        engine = TranscriptionEngine()
        result = engine.transcribe(Path("test.mp3"))
        
        assert result.text == "Hello world"
        assert result.language == "en"
        assert len(result.segments) == 1


class TestAudioInfo:
    """Tests for AudioInfo dataclass."""
    
    def test_duration_formatting(self):
        """Test duration formatting."""
        info = AudioInfo(
            path=Path("test.mp3"),
            duration_seconds=125.0,
            format="mp3",
            channels=2,
            sample_rate=44100
        )
        
        assert info.duration_formatted == "02:05"
