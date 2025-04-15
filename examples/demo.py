"""Quick demo: transcribe a file and print timestamped output.

Usage:
    python examples/demo.py audio.wav
    python examples/demo.py audio.wav --model small --device cuda
"""

import argparse
import sys

from stream_whisper.asr import WhisperASR
from stream_whisper.chunker import OverlapChunker
from stream_whisper.utils import load_audio
from stream_whisper.vad import SileroVAD


def run(filepath, model_size="base", device="cpu", language=None):
    print(f"[demo] Loading: {filepath}")
    audio, sr = load_audio(filepath)
    print(f"[demo] Duration: {len(audio)/sr:.1f}s")

    asr = WhisperASR(model_size=model_size, device=device, language=language)
    vad = SileroVAD()
    chunker = OverlapChunker(chunk_sec=30.0, overlap_sec=2.0)

    print("[demo] Transcribing...\n")
    for chunk in chunker.iter_chunks(audio):
        audio_chunk, has_speech = vad.filter_silence(chunk.audio)
        if not has_speech:
            continue
        result = asr.transcribe(audio_chunk, chunk_start_time=chunk.start_time)
        if result:
            print(f"[{result.start_time:.2f}s] {result.text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", default="base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--language", default=None)
    args = parser.parse_args()
    run(args.audio, args.model, args.device, args.language)
