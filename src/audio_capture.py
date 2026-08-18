"""
Audio capture with Voice Activity Detection (VAD).

Uses PyAudio for mic input and Silero VAD to detect speech boundaries.
Emits events:
    - on_speech_start: user began speaking
    - on_speech_end(audio_bytes): user stopped speaking, here's the audio
    - on_speech_chunk(audio_bytes): partial audio while user is speaking
"""

import asyncio
import collections
import numpy as np
import torch
import wave
import io
from dataclasses import dataclass


@dataclass
class VADConfig:
    # Audio settings
    sample_rate: int = 16000  # Silero expects 16kHz
    channels: int = 1
    chunk_duration_ms: int = 32  # 64ms chunks — need at least 512 samples for Silero at 16kHz
    dtype: np.dtype = np.dtype("int16")

    # VAD settings
    threshold: float = 0.5  # speech probability threshold
    min_speech_duration_ms: int = 250  # ignore speech shorter than this
    min_silence_duration_ms: int = 700  # silence before we consider speech done
    # ^ this is the key tuning knob — too low = cuts off mid-sentence
    #   too high = adds latency before processing starts

    # Pre-speech buffer — keep N ms of audio BEFORE speech was detected
    # so we don't clip the beginning of words
    pre_speech_buffer_ms: int = 300

    @property
    def chunk_size(self) -> int:
        """Number of samples per chunk."""
        return int(self.sample_rate * self.chunk_duration_ms / 1000)

    @property
    def min_speech_chunks(self) -> int:
        return int(self.min_speech_duration_ms / self.chunk_duration_ms)

    @property
    def min_silence_chunks(self) -> int:
        return int(self.min_silence_duration_ms / self.chunk_duration_ms)

    @property
    def pre_speech_chunks(self) -> int:
        return int(self.pre_speech_buffer_ms / self.chunk_duration_ms)


class VoiceActivityDetector:
    """
    Processes audio chunks and detects speech start/end boundaries.

    This is intentionally separated from audio capture so you can
    swap in a different VAD (WebRTC VAD, custom model, etc.) easily.
    """

    def __init__(self, config: VADConfig | None = None):
        self.config = config or VADConfig()

        # Load Silero VAD
        self.model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        self.model.eval()

        # State
        self._is_speaking = False
        self._speech_chunks: list[bytes] = []
        self._silence_count = 0
        self._speech_count = 0

        # Ring buffer for pre-speech audio
        self._pre_buffer: collections.deque[bytes] = collections.deque(
            maxlen=self.config.pre_speech_chunks
        )

    def reset(self) -> None:
        """Reset state for a new listening session."""
        self._is_speaking = False
        self._speech_chunks = []
        self._silence_count = 0
        self._speech_count = 0
        self._pre_buffer.clear()
        self.model.reset_states()

    def process_chunk(self, audio_bytes: bytes) -> dict:
        """
        Feed a chunk of audio. Returns an event dict:
            {"event": "speech_start"} — user started talking
            {"event": "speech_end", "audio": bytes} — user stopped, full audio
            {"event": "speech_chunk", "audio": bytes} — partial while speaking
            {"event": "none"} — nothing interesting happened
        """
        # Convert bytes to float tensor for Silero
        audio_int16 = np.frombuffer(audio_bytes, dtype=self.config.dtype)
        audio_float = audio_int16.astype(np.float32) / 32768.0
        tensor = torch.from_numpy(audio_float)

        # Get speech probability
        with torch.no_grad():
            prob = self.model(tensor, self.config.sample_rate).item()

        is_speech = prob > self.config.threshold

        if not self._is_speaking:
            # Not currently in speech
            self._pre_buffer.append(audio_bytes)

            if is_speech:
                self._speech_count += 1
                if self._speech_count >= self.config.min_speech_chunks:
                    # Speech confirmed — transition
                    self._is_speaking = True
                    self._silence_count = 0
                    # Include pre-buffer so we don't clip word starts
                    self._speech_chunks = list(self._pre_buffer)
                    self._speech_chunks.append(audio_bytes)
                    self._pre_buffer.clear()
                    return {"event": "speech_start"}
            else:
                self._speech_count = 0
            return {"event": "none"}

        else:
            # Currently in speech
            self._speech_chunks.append(audio_bytes)

            if not is_speech:
                self._silence_count += 1
                if self._silence_count >= self.config.min_silence_chunks:
                    # Speech ended
                    self._is_speaking = False
                    full_audio = b"".join(self._speech_chunks)
                    self._speech_chunks = []
                    self._speech_count = 0
                    self._silence_count = 0
                    return {"event": "speech_end", "audio": full_audio}
            else:
                self._silence_count = 0

            return {"event": "speech_chunk", "audio": audio_bytes}


def audio_bytes_to_wav(audio_bytes: bytes, config: VADConfig) -> bytes:
    """Convert raw PCM bytes to WAV format (needed for some STT APIs)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(config.channels)
        wf.setsampwidth(2)  # 16-bit = 2 bytes
        wf.setframerate(config.sample_rate)
        wf.writeframes(audio_bytes)
    return buf.getvalue()
