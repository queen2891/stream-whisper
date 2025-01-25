import numpy as np
import torch
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

# Switched from webrtcvad to silero-vad — much better accuracy on short clips
# and handles edge cases (noise, music) more robustly


class SileroVAD:
    """
    Voice Activity Detection using Silero VAD.

    Wrapper around the official silero-vad model for detecting speech
    in audio chunks. Lazy-loads the model on first use.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 300,
        sample_rate: int = 16000,
        device: str = "cpu",
    ):
        self.threshold = threshold
        self.min_speech_ms = min_speech_duration_ms
        self.min_silence_ms = min_silence_duration_ms
        self.sample_rate = sample_rate
        self.device = device
        self._model = None
        self._utils = None

    def _load_model(self):
        if self._model is not None:
            return
        logger.info("Loading Silero VAD model...")
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
        )
        self._model = model.to(self.device)
        self._utils = utils
        logger.info("Silero VAD loaded.")

    def is_speech(self, audio: np.ndarray) -> bool:
        """Return True if audio chunk likely contains speech."""
        self._load_model()
        tensor = torch.from_numpy(audio).float()
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.to(self.device)
        with torch.no_grad():
            prob = self._model(tensor, self.sample_rate).item()
        return prob >= self.threshold

    def get_speech_timestamps(self, audio: np.ndarray) -> List[dict]:
        """Returns list of speech timestamp dicts with 'start'/'end' in samples."""
        self._load_model()
        get_speech_ts = self._utils[0]
        tensor = torch.from_numpy(audio).float().to(self.device)
        timestamps = get_speech_ts(
            tensor,
            self._model,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_ms,
            min_silence_duration_ms=self.min_silence_ms,
            sampling_rate=self.sample_rate,
        )
        return timestamps

    def filter_silence(self, audio: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Filter silence. Returns (audio, has_speech).
        Returns empty array if no speech detected.
        """
        if not self.is_speech(audio):
            return np.array([], dtype=np.float32), False
        return audio, True
