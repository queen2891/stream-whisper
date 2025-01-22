"""Voice Activity Detection - initial attempt using webrtcvad."""
import numpy as np
import logging

logger = logging.getLogger(__name__)

# TODO: webrtcvad works okay but has issues with short clips and non-16kHz input
# switching to silero-vad might be better


class WebRTCVAD:
    """VAD using webrtcvad library."""

    def __init__(self, aggressiveness: int = 2, sample_rate: int = 16000):
        import webrtcvad
        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        self.frame_duration_ms = 30  # 10, 20, or 30 ms

    def _to_frames(self, audio: np.ndarray):
        """Split audio into 30ms frames for webrtcvad."""
        n = int(self.sample_rate * self.frame_duration_ms / 1000) * 2  # int16 bytes
        raw = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        for i in range(0, len(raw), n):
            frame = raw[i:i + n]
            if len(frame) == n:
                yield frame

    def is_speech(self, audio: np.ndarray) -> bool:
        """Return True if majority of frames contain speech."""
        frames = list(self._to_frames(audio))
        if not frames:
            return False
        speech_count = sum(
            1 for f in frames if self.vad.is_speech(f, self.sample_rate)
        )
        return speech_count / len(frames) > 0.3

    def filter_silence(self, audio: np.ndarray):
        has_speech = self.is_speech(audio)
        if not has_speech:
            return np.array([], dtype=np.float32), False
        return audio, True
