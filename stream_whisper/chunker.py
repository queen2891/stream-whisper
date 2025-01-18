import numpy as np
from typing import Iterator
from dataclasses import dataclass


@dataclass
class AudioChunk:
    audio: np.ndarray
    start_time: float
    end_time: float
    sample_rate: int


class OverlapChunker:
    """Splits audio into overlapping chunks for streaming inference."""

    def __init__(
        self,
        chunk_sec: float = 5.0,
        overlap_sec: float = 1.0,
        sample_rate: int = 16000,
    ):
        if overlap_sec >= chunk_sec:
            raise ValueError("overlap_sec must be less than chunk_sec")
        self.chunk_sec = chunk_sec
        self.overlap_sec = overlap_sec
        self.sample_rate = sample_rate

        self.chunk_samples = int(chunk_sec * sample_rate)
        self.overlap_samples = int(overlap_sec * sample_rate)
        self.step_samples = self.chunk_samples - self.overlap_samples

    def iter_chunks(self, audio: np.ndarray) -> Iterator[AudioChunk]:
        """Yield overlapping chunks from a full audio array."""
        total = len(audio)
        pos = 0
        while pos < total:
            end = min(pos + self.chunk_samples, total)
            chunk_audio = audio[pos:end]
            start_time = pos / self.sample_rate
            end_time = end / self.sample_rate
            yield AudioChunk(
                audio=chunk_audio,
                start_time=start_time,
                end_time=end_time,
                sample_rate=self.sample_rate,
            )
            if end == total:
                break
            pos += self.step_samples

    def iter_stream(self, buffer: np.ndarray, finalize: bool = False):
        """
        Process a streaming buffer, returning ready chunks and the remaining tail.

        Args:
            buffer: accumulated audio buffer
            finalize: if True, flush the remaining buffer as a final chunk

        Returns:
            (chunks, remaining): chunks ready to process, audio tail for next call
        """
        from typing import List, Tuple
        chunks = []
        while len(buffer) >= self.chunk_samples:
            chunk_audio = buffer[:self.chunk_samples]
            chunks.append(AudioChunk(
                audio=chunk_audio,
                start_time=0.0,  # caller is responsible for tracking absolute time
                end_time=self.chunk_sec,
                sample_rate=self.sample_rate,
            ))
            buffer = buffer[self.step_samples:]

        if finalize and len(buffer) > 0:
            chunks.append(AudioChunk(
                audio=buffer,
                start_time=0.0,
                end_time=len(buffer) / self.sample_rate,
                sample_rate=self.sample_rate,
            ))
            buffer = np.array([], dtype=np.float32)

        return chunks, buffer
