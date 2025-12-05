# Stream-Whisper: Real-Time Streaming ASR
> Whisper, but it doesn't make you wait.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Real-time streaming speech recognition built on top of [faster-whisper](https://github.com/guillaumekl/faster-whisper). Uses Silero VAD for silence filtering and an overlap-based chunker to handle context across chunk boundaries.

I built this because most Whisper wrappers either batch the entire file or give you choppy output with no context carry-over. This tries to fix that.

## Features

- VAD-gated chunking — only sends speech to the model, skips silence
- Overlapping windows to preserve context at chunk edges
- Word-level timestamps (when using faster-whisper's word alignment)
- WebSocket server for integrating into other apps
- Language auto-detection
- Translate mode (speech → English)

## Installation

```bash
pip install -e .
```

Requires Python 3.9+. The silero-vad model is downloaded automatically on first use (~5MB).

## Quick Start

**Transcribe a file:**
```bash
python scripts/transcribe.py audio.wav
python scripts/transcribe.py audio.wav --model small --language zh
python scripts/transcribe.py audio.wav --task translate  # translate to English
```

**Start the WebSocket server:**
```python
from stream_whisper.server import StreamingASRServer

server = StreamingASRServer(model_size="base", device="cpu")
server.run()  # listens on ws://0.0.0.0:8765
```

**Send audio from Python:**
```python
import asyncio
from stream_whisper.client import transcribe_file

asyncio.run(transcribe_file("audio.wav", uri="ws://localhost:8765"))
```

**Use the ASR engine directly:**
```python
from stream_whisper.asr import WhisperASR
from stream_whisper.utils import load_audio

asr = WhisperASR(model_size="base", language="en")
audio, _ = load_audio("speech.wav")
result = asr.transcribe(audio)
print(result.text)
for w in result.words:
    print(f"  {w.word}: {w.start:.2f}s - {w.end:.2f}s")
```

## Architecture

```
Audio input (microphone / file)
        ↓
  OverlapChunker      → splits into 5s chunks with 1s overlap
        ↓
   SileroVAD          → filters silence chunks
        ↓
   WhisperASR         → faster-whisper transcription
        ↓
 TranscriptionResult  → text + word timestamps
```

For streaming, the WebSocket server wraps this pipeline:
- Client streams PCM int16 audio over WebSocket
- Server accumulates, chunks, runs VAD+ASR
- Server sends JSON transcript events back

## Configuration

See `configs/default.yaml` for all options:

```yaml
model:
  size: "base"       # tiny, base, small, medium, large-v3
  device: "cpu"      # cpu or cuda
  language: null     # null = auto-detect

chunker:
  chunk_sec: 5.0
  overlap_sec: 1.0

vad:
  enabled: true
  threshold: 0.5
```

## Running Tests

```bash
pytest tests/
```

## Notes

- With `model_size="base"` on CPU, RTF is roughly 0.3x on short clips (3x faster than real-time).
- Increasing `overlap_sec` improves accuracy at boundaries but increases latency.
- The VAD model occasionally misses quiet speech — lower `vad.threshold` if you're getting dropped words.

## License

MIT
