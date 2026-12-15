"""
Text-to-Speech component.

Supports:
    - ElevenLabs (best quality, paid)
    - Edge TTS (free, decent quality, good for development)

The interface is the same: feed text in, get PCM audio chunks out.
"""

import asyncio
import os
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing


@dataclass
class TTSConfig:
    provider: str = "edge"  # "elevenlabs" or "edge" (free)
    # ElevenLabs settings
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel — clear, neutral
    elevenlabs_model: str = "eleven_turbo_v2"  # optimized for latency
    # Edge TTS settings (free Microsoft TTS)
    edge_voice: str = "en-US-AriaNeural"
    # Output format
    sample_rate: int = 24000  # Most TTS APIs output 24kHz
    output_format: str = "pcm"  # raw PCM for lowest latency (no decoding overhead)


class TTSProvider(ABC):
    """Base class for TTS providers."""

    @abstractmethod
    def synthesize_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        """Convert text to audio, yielding raw 16-bit mono PCM chunks."""


class ElevenLabsTTS(TTSProvider):
    """
    ElevenLabs streaming TTS.
    ~200-400ms latency with turbo model.
    """

    BASE_URL = "https://api.elevenlabs.io"

    def __init__(self, config: TTSConfig):
        self.config = config
        self.api_key = config.elevenlabs_api_key or os.getenv(
            "ELEVENLABS_API_KEY", ""
        )

    async def synthesize_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        import aiohttp

        url = (
            f"{self.BASE_URL}/v1/text-to-speech/"
            f"{self.config.elevenlabs_voice_id}/stream"
        )
        payload = {
            "text": text,
            "model_id": self.config.elevenlabs_model,
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                # Must be a query parameter: in the body it is ignored and the
                # API returns MP3, which plays back as noise.
                params={"output_format": f"pcm_{self.config.sample_rate}"},
                json=payload,
                headers={"xi-api-key": self.api_key},
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"ElevenLabs error {resp.status}: {await resp.text()}"
                    )
                async for chunk in resp.content.iter_chunked(4096):
                    yield chunk


class EdgeTTS(TTSProvider):
    """
    Microsoft Edge TTS — free, no API key needed.
    Streams through ffmpeg for real-time playback.
    """

    def __init__(self, config: TTSConfig):
        self.config = config

    async def synthesize_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        import edge_tts

        # MP3 in via stdin, raw PCM out via stdout
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-i", "pipe:0",
            "-f", "s16le", "-ar", str(self.config.sample_rate), "-ac", "1",
            "pipe:1",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

        async def feed() -> None:
            try:
                communicate = edge_tts.Communicate(text, self.config.edge_voice)
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        proc.stdin.write(chunk["data"])
                        await proc.stdin.drain()
            finally:
                proc.stdin.close()  # lets ffmpeg finish, even on error

        feeder = asyncio.create_task(feed())
        try:
            while pcm_chunk := await proc.stdout.read(4096):
                yield pcm_chunk
            await feeder  # surface any Edge TTS error
        finally:
            feeder.cancel()
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.wait()


class AudioPlayer:
    """
    Plays audio chunks through the speaker.
    To stop playback, cancel the task running play_stream().
    """

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate

    async def play_stream(
        self,
        audio: AsyncGenerator[bytes, None],
        on_start: Callable[[], None],
    ) -> None:
        """Play raw PCM audio, calling on_start when the first chunk plays."""
        import pyaudio

        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=1024,
        )
        started = False
        pending = b""

        try:
            async with aclosing(audio):
                async for chunk in audio:
                    # Network chunks can split a 2-byte sample in half
                    pending += chunk
                    usable = len(pending) - len(pending) % 2
                    data, pending = pending[:usable], pending[usable:]
                    if not data:
                        continue
                    if not started:
                        started = True
                        on_start()

                    write = asyncio.get_running_loop().run_in_executor(
                        None, stream.write, data
                    )
                    try:
                        await asyncio.shield(write)
                    except asyncio.CancelledError:
                        # Closing the stream mid-write can crash PortAudio;
                        # one chunk is under 100ms, so let it finish.
                        await asyncio.wait([write])
                        raise
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()


def get_tts_provider(config: TTSConfig) -> TTSProvider:
    """Factory function to get the right TTS provider."""
    if config.provider == "elevenlabs":
        return ElevenLabsTTS(config)
    elif config.provider == "edge":
        return EdgeTTS(config)
    else:
        raise ValueError(f"Unknown TTS provider: {config.provider}")

