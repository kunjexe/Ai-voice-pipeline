"""
Speech-to-Text via Deepgram streaming WebSocket.

Why Deepgram over Whisper:
    - Streaming (partial results as user speaks)
    - ~300ms latency vs Whisper's batch processing
    - No GPU needed on your machine

You can swap this for Whisper if you want fully local.
"""

import asyncio
import json
import os
import websockets
from dataclasses import dataclass


@dataclass
class STTConfig:
    api_key: str = ""
    model: str = "nova-2"  # Deepgram's best model
    language: str = "en"
    sample_rate: int = 16000
    encoding: str = "linear16"
    channels: int = 1
    # Send interim (partial) results — useful for pre-computing LLM response
    interim_results: bool = True
    # Endpoint detection — Deepgram's built-in silence detection
    endpointing: int = 300  # ms of silence before finalizing

    @property
    def ws_url(self) -> str:
        params = (
            f"model={self.model}"
            f"&language={self.language}"
            f"&sample_rate={self.sample_rate}"
            f"&encoding={self.encoding}"
            f"&channels={self.channels}"
            f"&interim_results={'true' if self.interim_results else 'false'}"
            f"&endpointing={self.endpointing}"
        )
        return f"wss://api.deepgram.com/v1/listen?{params}"


class DeepgramSTT:
    """
    Streaming STT client.

    Usage:
        stt = DeepgramSTT(config)
        async with stt.connect() as session:
            session.send_audio(chunk)  # feed audio chunks
            async for transcript in session.transcripts():
                print(transcript)
    """

    def __init__(self, config: STTConfig | None = None):
        self.config = config or STTConfig()
        if not self.config.api_key:
            self.config.api_key = os.getenv("DEEPGRAM_API_KEY", "")

    def connect(self) -> "STTSession":
        return STTSession(self.config)


class STTSession:
    """A single STT streaming session (one user utterance)."""

    def __init__(self, config: STTConfig):
        self.config = config
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._transcript_queue: asyncio.Queue[dict] = asyncio.Queue()
        self._receive_task: asyncio.Task | None = None

    async def __aenter__(self) -> "STTSession":
        headers = {"Authorization": f"Token {self.config.api_key}"}
        self._ws = await websockets.connect(
            self.config.ws_url,
            additional_headers=headers,
        )
        # Start receiving transcripts in the background
        self._receive_task = asyncio.create_task(self._receive_loop())
        return self

    async def __aexit__(self, *args) -> None:
        if self._ws:
            # Send close message to Deepgram
            await self._ws.send(json.dumps({"type": "CloseStream"}))
            if self._receive_task:
                self._receive_task.cancel()
                try:
                    await self._receive_task
                except asyncio.CancelledError:
                    pass
            await self._ws.close()

    async def send_audio(self, audio_bytes: bytes) -> None:
        """Send raw audio bytes to Deepgram."""
        if self._ws:
            await self._ws.send(audio_bytes)

    async def _receive_loop(self) -> None:
        """Background task: read Deepgram messages and queue transcripts."""
        try:
            async for msg in self._ws:
                data = json.loads(msg)
                if data.get("type") == "Results":
                    channel = data.get("channel", {})
                    alternatives = channel.get("alternatives", [])
                    if alternatives:
                        transcript = alternatives[0].get("transcript", "")
                        is_final = data.get("is_final", False)
                        if transcript.strip():
                            await self._transcript_queue.put(
                                {
                                    "text": transcript,
                                    "is_final": is_final,
                                    "confidence": alternatives[0].get(
                                        "confidence", 0.0
                                    ),
                                }
                            )
        except websockets.ConnectionClosed:
            pass

    async def transcripts(self):
        """Async generator yielding transcript results."""
        while True:
            try:
                result = await asyncio.wait_for(
                    self._transcript_queue.get(), timeout=5.0
                )
                yield result
            except asyncio.TimeoutError:
                # No transcript for 5 seconds — probably done
                break


class OfflineSTT:
    """
    Fallback: batch STT using a local Whisper model or API.
    Use this if you don't have a Deepgram key.
    Slower but free and fully local.
    """

    def __init__(self):
        # Lazy import — whisper is optional
        try:
            import whisper
            self.model = whisper.load_model("medium")  # or "small", "large"
        except ImportError:
            raise ImportError("pip install openai-whisper for offline STT")

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe a complete audio segment."""
        import numpy as np
        import whisper

        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32768.0

        result = self.model.transcribe(
            audio_float,
            language="en",
            fp16=False,
        )
        return result["text"].strip()
