"""WebSocket server for streaming ASR. WIP."""
import asyncio
import json
import logging
import numpy as np
import websockets

from .asr import WhisperASR
from .vad import SileroVAD
from .chunker import OverlapChunker
from .utils import int16_to_float32

logger = logging.getLogger(__name__)


class StreamingASRServer:
    """WebSocket server for real-time ASR. Protocol TBD."""

    def __init__(self, model_size="base", device="cpu", host="0.0.0.0", port=8765):
        self.host = host
        self.port = port
        self.asr = WhisperASR(model_size=model_size, device=device)
        # TODO: add VAD and chunker config
        self.chunker = OverlapChunker()
        self.vad = SileroVAD()

    async def handle_client(self, websocket, path="/"):
        logger.info(f"Client connected: {websocket.remote_address}")
        # TODO: implement streaming protocol
        await websocket.send(json.dumps({"type": "hello"}))
        async for message in websocket:
            pass

    async def serve(self):
        logger.info(f"Starting on ws://{self.host}:{self.port}")
        async with websockets.serve(self.handle_client, self.host, self.port):
            await asyncio.Future()

    def run(self):
        asyncio.run(self.serve())
