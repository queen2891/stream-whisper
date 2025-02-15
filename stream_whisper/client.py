"""Simple WebSocket client for testing StreamingASRServer.

Sends audio from a file and prints transcriptions as they arrive.
"""

import asyncio
import json
import logging
import numpy as np
import soundfile as sf
import websockets
from typing import Optional

logger = logging.getLogger(__name__)

FRAME_SIZE = 1600  # 100ms at 16kHz


async def transcribe_file(
    filepath: str,
    uri: str = "ws://localhost:8765",
    language: Optional[str] = None,
):
    """Send a WAV file to the ASR server and print results."""
    audio, sr = sf.read(filepath, dtype="int16")
    if audio.ndim > 1:
        audio = audio[:, 0]

    async with websockets.connect(uri) as ws:
        if language:
            await ws.send(json.dumps({"type": "config", "language": language}))

        for i in range(0, len(audio), FRAME_SIZE):
            frame = audio[i:i + FRAME_SIZE]
            await ws.send(frame.tobytes())
            await asyncio.sleep(0)

        await ws.send(json.dumps({"type": "eos"}))

        while True:
            msg = await ws.recv()
            data = json.loads(msg)
            if data["type"] == "done":
                break
            elif data["type"] == "transcript":
                ts = f"[{data['start']:.2f} - {data['end']:.2f}]"
                print(f"{ts} {data['text']}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m stream_whisper.client <audio_file> [ws://host:port] [lang]")
        sys.exit(1)

    filepath = sys.argv[1]
    uri = sys.argv[2] if len(sys.argv) > 2 else "ws://localhost:8765"
    lang = sys.argv[3] if len(sys.argv) > 3 else None

    asyncio.run(transcribe_file(filepath, uri, lang))
