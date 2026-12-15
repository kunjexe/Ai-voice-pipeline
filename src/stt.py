"""
Speech-to-Text via Deepgram streaming WebSocket.

Why Deepgram over Whisper:
    - Streaming (partial results as user speaks)
    - ~300ms latency vs Whisper's batch processing
    - No GPU needed on your machine

You can swap this for Whisper if you want fully local.
"""

import json
import os
import threading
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
            await session.send_audio(chunk)  # feed audio chunks
            await session.finish()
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
        self._ws = None

    async def __aenter__(self) -> "STTSession":
        self._ws = await websockets.connect(
            self.config.ws_url,
            additional_headers={"Authorization": f"Token {self.config.api_key}"},
        )
        return self

    async def __aexit__(self, *args) -> None:
        await self._ws.close()

    async def send_audio(self, audio_bytes: bytes) -> None:
        """Send raw PCM audio (matching config.encoding) to Deepgram."""
        await self._ws.send(audio_bytes)

    async def finish(self) -> None:
        """
        Tell Deepgram there is no more audio. It transcribes what it has left,
        sends the final results, then closes the connection.
        """
        await self._ws.send(json.dumps({"type": "CloseStream"}))

    async def transcripts(self):
        """Yield transcript results until Deepgram closes the connection."""
        async for msg in self._ws:
            data = json.loads(msg)
            if data.get("type") != "Results":
                continue
            alternatives = data.get("channel", {}).get("alternatives", [])
            if alternatives and alternatives[0].get("transcript", "").strip():
                yield {
                    "text": alternatives[0]["transcript"],
                    "is_final": data.get("is_final", False),
                    "confidence": alternatives[0].get("confidence", 0.0),
                }


class OfflineSTT:
    """
    Fallback: batch STT using a local Whisper model or API.
    Use this if you don't have a Deepgram key.
    Slower but free and fully local.
    """

    def __init__(self):
        # An interrupted turn leaves its transcription thread running, and the
        # model isn't safe to use from two threads at once.
        self._lock = threading.Lock()
        # Lazy import — whisper is optional
        try:
            import whisper
            self.model = whisper.load_model("medium")  # or "small", "large"
        except ImportError:
            raise ImportError("pip install openai-whisper for offline STT")

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe a complete audio segment."""
        import numpy as np

        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32768.0

        with self._lock:
            result = self.model.transcribe(
                audio_float,
                language="en",
                fp16=False,
            )
        return result["text"].strip()
