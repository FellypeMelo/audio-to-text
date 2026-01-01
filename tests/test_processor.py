"""
Tests for the audio processor.
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import subprocess
import json

from src.audio.processor import AudioProcessor, AudioProcessingError
from src.config.settings import SUPPORTED_AUDIO_FORMATS


class TestAudioProcessor:
    """Tests for AudioProcessor."""
    
    @patch("src.audio.processor.subprocess.run")
    def test_supported_formats(self, mock_run):
        """Test format support detection."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        # Supported formats
        assert processor.is_supported(Path("test.mp3")) is True
        assert processor.is_supported(Path("test.wav")) is True
        assert processor.is_supported(Path("test.m4a")) is True
        assert processor.is_supported(Path("test.flac")) is True
        
        # Unsupported formats
        assert processor.is_supported(Path("test.txt")) is False
        assert processor.is_supported(Path("test.pdf")) is False
    
    @patch("src.audio.processor.subprocess.run")
    def test_case_insensitive_format_check(self, mock_run):
        """Test that format check is case insensitive."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        assert processor.is_supported(Path("test.MP3")) is True
        assert processor.is_supported(Path("test.Wav")) is True
    
    @patch("src.audio.processor.subprocess.run")
    def test_validate_files_filters_invalid(self, mock_run, tmp_path):
        """Test that validate_files filters out invalid files."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        # Create test files
        valid_file = tmp_path / "audio.mp3"
        valid_file.touch()
        
        invalid_file = tmp_path / "document.txt"
        invalid_file.touch()
        
        files = [valid_file, invalid_file]
        valid = processor.validate_files(files)
        
        assert len(valid) == 1
        assert valid[0] == valid_file
    
    @patch("src.audio.processor.subprocess.run")
    def test_validate_files_raises_on_no_valid_files(self, mock_run, tmp_path):
        """Test error when no valid files found."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        invalid_file = tmp_path / "document.txt"
        invalid_file.touch()
        
        with pytest.raises(AudioProcessingError) as exc_info:
            processor.validate_files([invalid_file])
        
        assert "No valid audio files found" in str(exc_info.value)
    
    @patch("src.audio.processor.subprocess.run")
    def test_discover_audio_files(self, mock_run, tmp_path):
        """Test audio file discovery in directory."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        # Create test files
        (tmp_path / "audio1.mp3").touch()
        (tmp_path / "audio2.wav").touch()
        (tmp_path / "document.txt").touch()
        
        files = list(processor.discover_audio_files(tmp_path))
        
        assert len(files) == 2
        assert all(processor.is_supported(f) for f in files)
    
    @patch("src.audio.processor.subprocess.run")
    def test_discover_files_invalid_directory(self, mock_run):
        """Test error on invalid directory."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        with pytest.raises(AudioProcessingError) as exc_info:
            list(processor.discover_audio_files(Path("/nonexistent/dir")))
        
        assert "is not a valid directory" in str(exc_info.value)


class TestAudioProcessorValidation:
    """Tests for file validation methods."""
    
    @patch("src.audio.processor.subprocess.run")
    def test_validate_nonexistent_file(self, mock_run):
        """Test validation of nonexistent file."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        with pytest.raises(AudioProcessingError) as exc_info:
            processor._validate_file(Path("/nonexistent/file.mp3"))
        
        assert "File not found" in str(exc_info.value)
    
    @patch("src.audio.processor.subprocess.run")
    def test_validate_directory_as_file(self, mock_run, tmp_path):
        """Test validation rejects directories."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        with pytest.raises(AudioProcessingError) as exc_info:
            processor._validate_file(tmp_path)
        
        assert "Not a file" in str(exc_info.value)
    
    @patch("src.audio.processor.subprocess.run")
    def test_validate_unsupported_format(self, mock_run, tmp_path):
        """Test validation of unsupported format."""
        mock_run.return_value = MagicMock(returncode=0)
        processor = AudioProcessor()
        
        txt_file = tmp_path / "test.txt"
        txt_file.touch()
        
        with pytest.raises(AudioProcessingError) as exc_info:
            processor._validate_file(txt_file)
        
        assert "Unsupported format" in str(exc_info.value)


class TestAudioInfo:
    """Tests for audio info extraction."""
    
    @patch("src.audio.processor.subprocess.run")
    def test_get_audio_info(self, mock_run, tmp_path):
        """Test audio info extraction via ffprobe."""
        # Mock ffprobe version check
        mock_run.return_value = MagicMock(returncode=0)
        
        processor = AudioProcessor()
        
        # Create test file
        test_file = tmp_path / "test.mp3"
        test_file.touch()
        
        # Mock ffprobe output for get_audio_info
        probe_output = {
            "format": {"duration": "125.5"},
            "streams": [
                {"codec_type": "audio", "channels": 2, "sample_rate": "44100"}
            ]
        }
        
        def run_side_effect(*args, **kwargs):
            if "ffprobe" in args[0] and "-show_format" in args[0]:
                result = MagicMock()
                result.stdout = json.dumps(probe_output)
                return result
            return MagicMock(returncode=0)
        
        mock_run.side_effect = run_side_effect
        
        info = processor.get_audio_info(test_file)
        
        assert info.duration_seconds == 125.5
        assert info.channels == 2
        assert info.sample_rate == 44100
