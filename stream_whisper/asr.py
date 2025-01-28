import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    start_time: float
    end_time: float
    no_speech_prob: float = 0.0


class WhisperASR:
    """Wrapper around faster-whisper for chunk-based transcription."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "float32",
        language: Optional[str] = None,
        task: str = "transcribe",
        no_speech_threshold: float = 0.6,
        beam_size: int = 5,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.task = task
        self.no_speech_threshold = no_speech_threshold
        self.beam_size = beam_size
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return
        from faster_whisper import WhisperModel
        logger.info(f"Loading Whisper {self.model_size} on {self.device}")
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        logger.info("Model ready.")

    def transcribe(
        self,
        audio: np.ndarray,
        chunk_start_time: float = 0.0,
    ) -> Optional[TranscriptionResult]:
        """Transcribe a numpy float32 audio array (16kHz)."""
        self._load_model()
        if len(audio) == 0:
            return None

        segments, info = self._model.transcribe(
            audio,
            language=self.language,
            task=self.task,
            beam_size=self.beam_size,
            word_timestamps=False,
            no_speech_threshold=self.no_speech_threshold,
            vad_filter=False,
        )

        full_text = []
        seg_end = 0.0
        for seg in segments:
            if seg.no_speech_prob > self.no_speech_threshold:
                continue
            full_text.append(seg.text.strip())
            seg_end = seg.end

        if not full_text:
            return None

        return TranscriptionResult(
            text=" ".join(full_text),
            language=info.language if self.language is None else self.language,
            start_time=chunk_start_time,
            end_time=chunk_start_time + seg_end,
        )
