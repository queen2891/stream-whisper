#!/usr/bin/env python3
"""
CLI tool for offline transcription using stream-whisper.

Usage:
    python scripts/transcribe.py audio.wav
    python scripts/transcribe.py audio.wav --model small --device cuda --language zh
"""

import argparse
import logging
import sys

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Transcribe an audio file")
    parser.add_argument("audio", help="Path to audio file (WAV/MP3/FLAC)")
    parser.add_argument("--model", default="base", help="Whisper model size")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--language", default=None, help="Language code (e.g. 'en', 'zh')")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--no-timestamps", action="store_true")
    parser.add_argument("--no-vad", action="store_true", help="Disable VAD filtering")
    parser.add_argument("--chunk-sec", type=float, default=30.0)
    parser.add_argument("--overlap-sec", type=float, default=2.0)
    args = parser.parse_args()

    from stream_whisper.asr import WhisperASR
    from stream_whisper.chunker import OverlapChunker
    from stream_whisper.utils import load_audio
    from stream_whisper.vad import SileroVAD

    audio, sr = load_audio(args.audio)
    print(f"Loaded {len(audio)/sr:.1f}s of audio", file=sys.stderr)

    asr = WhisperASR(
        model_size=args.model,
        device=args.device,
        language=args.language,
        task=args.task,
        word_timestamps=not args.no_timestamps,
    )
    vad = None if args.no_vad else SileroVAD()
    chunker = OverlapChunker(chunk_sec=args.chunk_sec, overlap_sec=args.overlap_sec)

    for chunk in chunker.iter_chunks(audio):
        proc = chunk.audio
        if vad is not None:
            proc, has_speech = vad.filter_silence(proc)
            if not has_speech:
                continue

        result = asr.transcribe(proc, chunk_start_time=chunk.start_time)
        if result is None:
            continue

        if args.no_timestamps:
            print(result.text)
        else:
            print(f"[{chunk.start_time:.2f} - {chunk.end_time:.2f}] {result.text}")


if __name__ == "__main__":
    main()
