import asyncio
import json
import logging
import numpy as np
import websockets

from .asr import WhisperASR, TranscriptionResult
from .vad import SileroVAD
from .chunker import OverlapChunker
from .utils import int16_to_float32

logger = logging.getLogger(__name__)


class StreamingASRServer:
    """
    WebSocket server for real-time streaming ASR.

    Protocol:
      Client sends: binary PCM int16 audio frames (16kHz mono)
      Server sends: JSON transcription results

      Control messages (JSON):
        {"type": "config", "language": "en", "task": "transcribe"}
        {"type": "eos"}  — end of stream, flushes buffer
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        host: str = "0.0.0.0",
        port: int = 8765,
        chunk_sec: float = 5.0,
        overlap_sec: float = 1.0,
        vad_enabled: bool = True,
        vad_threshold: float = 0.5,
    ):
        self.model_size = model_size
        self.device = device
        self.host = host
        self.port = port
        self.chunk_sec = chunk_sec
        self.overlap_sec = overlap_sec
        self.vad_enabled = vad_enabled
        self.vad_threshold = vad_threshold

        self.asr = WhisperASR(model_size=model_size, device=device)
        self.vad = SileroVAD(threshold=vad_threshold) if vad_enabled else None
        self.chunker = OverlapChunker(chunk_sec=chunk_sec, overlap_sec=overlap_sec)

    def _result_to_dict(self, result: TranscriptionResult) -> dict:
        return {
            "type": "transcript",
            "text": result.text,
            "language": result.language,
            "start": round(result.start_time, 3),
            "end": round(result.end_time, 3),
        }

    async def handle_client(self, websocket, path="/"):
        logger.info(f"Client connected: {websocket.remote_address}")
        buffer = np.array([], dtype=np.float32)
        absolute_time = 0.0

        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    raw = np.frombuffer(message, dtype=np.int16)
                    audio = int16_to_float32(raw)
                    buffer = np.concatenate([buffer, audio])

                    chunks, buffer = self.chunker.iter_stream(buffer)
                    for chunk in chunks:
                        proc = chunk.audio
                        if self.vad is not None:
                            proc, has_speech = self.vad.filter_silence(proc)
                            if not has_speech:
                                absolute_time += self.chunker.step_samples / 16000
                                continue

                        result = self.asr.transcribe(proc, chunk_start_time=absolute_time)
                        absolute_time += self.chunker.step_samples / 16000

                        if result is not None:
                            await websocket.send(json.dumps(self._result_to_dict(result)))

                elif isinstance(message, str):
                    msg = json.loads(message)
                    if msg.get("type") == "eos":
                        if len(buffer) > 0:
                            if self.vad is not None:
                                buffer, has_speech = self.vad.filter_silence(buffer)
                            if len(buffer) > 0:
                                result = self.asr.transcribe(
                                    buffer, chunk_start_time=absolute_time
                                )
                                if result is not None:
                                    await websocket.send(
                                        json.dumps(self._result_to_dict(result))
                                    )
                        await websocket.send(json.dumps({"type": "done"}))
                        break
                    elif msg.get("type") == "config":
                        if "language" in msg:
                            self.asr.language = msg["language"]
                        if "task" in msg:
                            self.asr.task = msg["task"]
                        logger.info(f"Config updated: {msg}")

        except websockets.exceptions.ConnectionClosed:
            logger.info(f"Client disconnected: {websocket.remote_address}")
        except Exception as e:
            logger.error(f"Error handling client: {e}", exc_info=True)

    async def serve(self):
        logger.info(f"Starting ASR server on ws://{self.host}:{self.port}")
        async with websockets.serve(self.handle_client, self.host, self.port):
            await asyncio.Future()

    def run(self):
        asyncio.run(self.serve())
