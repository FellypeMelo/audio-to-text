"""
Core transcription engine using faster-whisper.

Provides high-accuracy audio transcription with progress tracking.
"""

from pathlib import Path
from typing import Callable

from faster_whisper import WhisperModel

from src.config.settings import TranscriptionSettings, ComputeDevice, ModelSize
from src.transcriber.models import TranscriptionResult, Segment


class TranscriptionError(Exception):
    """Raised when transcription fails."""
    pass


# Type alias for progress callback
ProgressCallback = Callable[[str, float], None]


class TranscriptionEngine:
    """
    Core transcription engine using OpenAI Whisper.
    
    Uses faster-whisper for 4x speedup over original implementation.
    Optimized for accuracy with configurable settings.
    """
    
    def __init__(self, settings: TranscriptionSettings | None = None):
        """
        Initialize the transcription engine.
        
        Args:
            settings: Transcription settings. Uses defaults if None.
        """
        self._settings = settings or TranscriptionSettings()
        self._model: WhisperModel | None = None
    
    @property
    def model(self) -> WhisperModel:
        """Lazy-load the Whisper model."""
        if self._model is None:
            self._model = self._load_model()
        return self._model
    
    def _load_model(self) -> WhisperModel:
        """Load the Whisper model with configured settings."""
        device = self._resolve_device()
        compute_type = self._settings.get_compute_type()
        
        try:
            return WhisperModel(
                self._settings.model_size.value,
                device=device,
                compute_type=compute_type
            )
        except Exception as e:
            raise TranscriptionError(
                f"Failed to load Whisper model '{self._settings.model_size.value}': {e}"
            ) from e
    
    def _resolve_device(self) -> str:
        """Resolve the compute device to use."""
        if self._settings.device == ComputeDevice.AUTO:
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self._settings.device.value
    
    def transcribe(
        self,
        audio_path: Path,
        on_progress: ProgressCallback | None = None
    ) -> TranscriptionResult:
        """
        Transcribe a single audio file.
        
        Args:
            audio_path: Path to the audio file.
            on_progress: Optional callback for progress updates.
            
        Returns:
            TranscriptionResult with full transcription.
            
        Raises:
            TranscriptionError: If transcription fails.
        """
        if on_progress:
            on_progress(f"Loading: {audio_path.name}", 0.0)
        
        try:
            segments_generator, info = self.model.transcribe(
                str(audio_path),
                language=self._settings.language,
                beam_size=self._settings.beam_size,
                best_of=self._settings.best_of,
                temperature=self._settings.temperature,
                vad_filter=self._settings.vad_filter,
                word_timestamps=self._settings.word_timestamps
            )
            
            # Collect segments with progress tracking
            segments = []
            full_text_parts = []
            
            for segment in segments_generator:
                segments.append(Segment(
                    start=segment.start,
                    end=segment.end,
                    text=segment.text
                ))
                full_text_parts.append(segment.text)
                
                if on_progress and info.duration > 0:
                    progress = min(segment.end / info.duration, 1.0)
                    on_progress(f"Transcribing: {audio_path.name}", progress)
            
            if on_progress:
                on_progress(f"Complete: {audio_path.name}", 1.0)
            
            return TranscriptionResult(
                source_path=audio_path,
                text=" ".join(full_text_parts).strip(),
                language=info.language,
                duration=info.duration,
                segments=tuple(segments)
            )
            
        except Exception as e:
            raise TranscriptionError(
                f"Transcription failed for '{audio_path}': {e}"
            ) from e
    
    def transcribe_batch(
        self,
        audio_paths: list[Path],
        on_progress: ProgressCallback | None = None,
        on_file_complete: Callable[[TranscriptionResult], None] | None = None
    ) -> list[TranscriptionResult]:
        """
        Transcribe multiple audio files.
        
        Args:
            audio_paths: List of audio file paths.
            on_progress: Optional callback for progress updates.
            on_file_complete: Optional callback when each file completes.
            
        Returns:
            List of TranscriptionResults.
        """
        results = []
        total = len(audio_paths)
        
        for index, audio_path in enumerate(audio_paths, 1):
            if on_progress:
                on_progress(
                    f"Processing file {index}/{total}: {audio_path.name}",
                    (index - 1) / total
                )
            
            try:
                result = self.transcribe(audio_path, on_progress)
                results.append(result)
                
                if on_file_complete:
                    on_file_complete(result)
                    
            except TranscriptionError as e:
                # Log error but continue with other files
                if on_progress:
                    on_progress(f"Error: {e}", index / total)
        
        return results
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        device = self._resolve_device()
        return {
            "model_size": self._settings.model_size.value,
            "device": device,
            "compute_type": self._settings.get_compute_type(),
            "vram_required_gb": self._settings.model_size.vram_required_gb,
        }
