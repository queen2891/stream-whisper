import numpy as np
import pytest
from stream_whisper.chunker import OverlapChunker, AudioChunk


def make_audio(duration_sec: float, sr: int = 16000) -> np.ndarray:
    return np.random.randn(int(duration_sec * sr)).astype(np.float32)


class TestOverlapChunker:
    def test_basic_chunking(self):
        chunker = OverlapChunker(chunk_sec=5.0, overlap_sec=1.0)
        audio = make_audio(12.0)
        chunks = list(chunker.iter_chunks(audio))
        assert len(chunks) > 0
        for c in chunks:
            assert isinstance(c, AudioChunk)
            assert c.audio.dtype == np.float32

    def test_chunk_sizes(self):
        chunker = OverlapChunker(chunk_sec=5.0, overlap_sec=1.0, sample_rate=16000)
        audio = make_audio(20.0)
        chunks = list(chunker.iter_chunks(audio))
        for c in chunks[:-1]:
            assert len(c.audio) == chunker.chunk_samples

    def test_short_audio(self):
        chunker = OverlapChunker(chunk_sec=5.0, overlap_sec=1.0)
        audio = make_audio(3.0)
        chunks = list(chunker.iter_chunks(audio))
        assert len(chunks) == 1
        assert len(chunks[0].audio) == len(audio)

    def test_invalid_overlap(self):
        with pytest.raises(ValueError):
            OverlapChunker(chunk_sec=3.0, overlap_sec=5.0)

    def test_stream_iter(self):
        chunker = OverlapChunker(chunk_sec=5.0, overlap_sec=1.0, sample_rate=16000)
        buffer = np.array([], dtype=np.float32)
        all_chunks = []
        for _ in range(12):
            new_audio = make_audio(1.0)
            buffer = np.concatenate([buffer, new_audio])
            chunks, buffer = chunker.iter_stream(buffer)
            all_chunks.extend(chunks)
        assert len(all_chunks) > 0

    def test_timestamps_nondecreasing(self):
        chunker = OverlapChunker(chunk_sec=5.0, overlap_sec=1.0)
        audio = make_audio(30.0)
        chunks = list(chunker.iter_chunks(audio))
        times = [c.start_time for c in chunks]
        assert times == sorted(times)

    def test_finalize_flushes_buffer(self):
        chunker = OverlapChunker(chunk_sec=5.0, overlap_sec=1.0, sample_rate=16000)
        buffer = make_audio(3.5)  # shorter than one chunk
        chunks, remaining = chunker.iter_stream(buffer, finalize=True)
        assert len(chunks) == 1
        assert len(remaining) == 0
