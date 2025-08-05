import numpy as np
import soundfile as sf
import torch
import torchaudio
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

TARGET_SR = 16000


def load_audio(path: str, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Load audio file and resample to target sample rate.

    Handles edge cases like stereo audio (downmix to mono) and
    non-standard sample rates (e.g. 8000Hz telephone audio, 44100Hz music).
    """
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        # Use torchaudio for high-quality resampling
        audio_t = torch.from_numpy(audio).unsqueeze(0)
        audio_t = torchaudio.functional.resample(
            audio_t, orig_freq=sr, new_freq=target_sr
        )
        audio = audio_t.squeeze(0).numpy()
    # Normalize to [-1, 1] if clipped
    peak = np.abs(audio).max()
    if peak > 1.0:
        logger.warning(f"Audio clipped (peak={peak:.2f}), normalizing")
        audio = audio / peak
    return audio, target_sr


def int16_to_float32(audio: np.ndarray) -> np.ndarray:
    return audio.astype(np.float32) / 32768.0


def float32_to_int16(audio: np.ndarray) -> np.ndarray:
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)


def get_duration(audio: np.ndarray, sr: int) -> float:
    return len(audio) / sr
