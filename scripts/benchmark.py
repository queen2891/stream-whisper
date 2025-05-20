#!/usr/bin/env python3
"""
Latency benchmark for stream-whisper.
Measures RTF (real-time factor) across different model sizes and chunk lengths.

Usage:
    python scripts/benchmark.py audio.wav
    python scripts/benchmark.py audio.wav --model small --chunk-sec 10
"""

import argparse
import time
import numpy as np

from stream_whisper.asr import WhisperASR
from stream_whisper.chunker import OverlapChunker
from stream_whisper.utils import load_audio


def benchmark(filepath, model_size, device, chunk_sec, overlap_sec, n_runs=3):
    audio, sr = load_audio(filepath)
    duration = len(audio) / sr
    print(f"Audio: {duration:.1f}s | Model: {model_size} | Chunk: {chunk_sec}s | Device: {device}")

    asr = WhisperASR(
        model_size=model_size,
        device=device,
        word_timestamps=False,  # disable for fair comparison
    )
    chunker = OverlapChunker(chunk_sec=chunk_sec, overlap_sec=overlap_sec)
    chunks = list(chunker.iter_chunks(audio))

    # warm up
    _ = asr.transcribe(chunks[0].audio)

    times = []
    for run in range(n_runs):
        t0 = time.perf_counter()
        for chunk in chunks:
            _ = asr.transcribe(chunk.audio)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        print(f"  Run {run+1}: {elapsed:.2f}s (RTF={elapsed/duration:.3f})")

    mean_rtf = np.mean([t / duration for t in times])
    print(f"\nMean RTF: {mean_rtf:.3f} (lower is faster)")
    print(f"  → {1/mean_rtf:.1f}x faster than real-time" if mean_rtf < 1 else f"  → {mean_rtf:.1f}x slower than real-time")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", default="base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-sec", type=float, default=5.0)
    parser.add_argument("--overlap-sec", type=float, default=1.0)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    benchmark(args.audio, args.model, args.device, args.chunk_sec, args.overlap_sec, args.runs)
