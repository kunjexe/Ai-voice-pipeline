"""
Text-to-Speech component.

Supports:
    - ElevenLabs (best quality, paid)
    - Edge TTS (free, decent quality, good for development)

The interface is the same: feed text chunks in, get audio chunks out.
"""

import asyncio
import os
import io
from dataclasses import dataclass
from abc import ABC, abstractmethod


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
    async def synthesize_stream(self, text: str) -> asyncio.Queue:
        """
        Convert text to audio, returning chunks via a queue.
        Queue receives bytes chunks, then None as sentinel.
        """
        pass


class ElevenLabsTTS(TTSProvider):
    """
    ElevenLabs streaming TTS.
    ~200-400ms latency with turbo model.
    """

    def __init__(self, config: TTSConfig):
        self.config = config
        self.api_key = config.elevenlabs_api_key or os.getenv(
            "ELEVENLABS_API_KEY", ""
        )

    async def synthesize_stream(self, text: str) -> asyncio.Queue:
        import aiohttp

        queue: asyncio.Queue = asyncio.Queue()

        async def _stream():
            url = (
                f"https://api.elevenlabs.io/v1/text-to-speech/"
                f"{self.config.elevenlabs_voice_id}/stream"
            )
            headers = {
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
            }
            payload = {
                "text": text,
                "model_id": self.config.elevenlabs_model,
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                },
                "output_format": "pcm_24000",  # raw PCM, 24kHz
            }
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        url, json=payload, headers=headers
                    ) as resp:
                        async for chunk in resp.content.iter_chunked(4096):
                            await queue.put(chunk)
            except Exception as e:
                print(f"ElevenLabs TTS error: {e}")
            finally:
                await queue.put(None)

        asyncio.create_task(_stream())
        return queue


class EdgeTTS(TTSProvider):
    """
    Microsoft Edge TTS — free, no API key needed.
    Streams through ffmpeg for real-time playback.
    """

    def __init__(self, config: TTSConfig):
        self.config = config

    async def synthesize_stream(self, text: str) -> asyncio.Queue:
        import edge_tts
        import subprocess

        queue: asyncio.Queue = asyncio.Queue()

        async def _stream():
            try:
                # Start ffmpeg process — MP3 in via stdin, raw PCM out via stdout
                proc = subprocess.Popen(
                    [
                        "ffmpeg", "-i", "pipe:0",
                        "-f", "s16le", "-ar", "24000", "-ac", "1",
                        "pipe:1"
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )

                # Feed Edge TTS audio chunks into ffmpeg stdin
                communicate = edge_tts.Communicate(text, self.config.edge_voice)
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        proc.stdin.write(chunk["data"])
                proc.stdin.close()

                # Read converted PCM from ffmpeg stdout
                while True:
                    pcm_chunk = proc.stdout.read(4096)
                    if not pcm_chunk:
                        break
                    await queue.put(pcm_chunk)

                proc.wait()
            except Exception as e:
                print(f"Edge TTS error: {e}")
            finally:
                await queue.put(None)

        asyncio.create_task(_stream())
        return queue


class AudioPlayer:
    """
    Plays audio chunks through the speaker.
    Tracks what has been played (for interruption handling).
    """

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self._is_playing = False
        self._stop_event = asyncio.Event()
        self.bytes_played = 0

    async def play_stream(self, audio_queue: asyncio.Queue) -> None:
        """Play raw PCM audio from a queue."""
        import pyaudio

        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=1024,
        )

        self._is_playing = True
        self._stop_event.clear()
        self.bytes_played = 0

        try:
            while self._is_playing:
                try:
                    chunk = await asyncio.wait_for(
                        audio_queue.get(), timeout=0.1
                    )
                except asyncio.TimeoutError:
                    if self._stop_event.is_set():
                        break
                    continue

                if chunk is None:
                    break
                if self._stop_event.is_set():
                    break

                await asyncio.get_event_loop().run_in_executor(
                    None, stream.write, chunk
                )
                self.bytes_played += len(chunk)

        finally:
            self._is_playing = False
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
