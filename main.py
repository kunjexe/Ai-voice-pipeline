"""
Voice Agent — entry point.

Usage:
    python main.py

Required environment variables:
    ANTHROPIC_API_KEY    — for Claude LLM
    DEEPGRAM_API_KEY     — for streaming STT (optional — falls back to Whisper)
    ELEVENLABS_API_KEY   — for ElevenLabs TTS (optional — falls back to Edge TTS)

Install:
    pip install -r requirements.txt
    # For Edge TTS (free): pip install edge-tts
    # For Whisper (free):  pip install openai-whisper
"""

import asyncio
import os
from dotenv import load_dotenv

from src.state import AgentContext
from src.audio_capture import VADConfig
from src.stt import STTConfig
from src.llm import LLMConfig
from src.tts import TTSConfig
from src.pipeline import VoiceAgentPipeline


def main():
    load_dotenv()

    # --- Configuration ---
    vad_config = VADConfig(
        threshold=0.5,
        min_silence_duration_ms=700,  # tune this: lower = faster but may cut off
        pre_speech_buffer_ms=300,
    )

    stt_config = STTConfig(
        api_key=os.getenv("DEEPGRAM_API_KEY", ""),
    )

    llm_config = LLMConfig(
        model="claude-sonnet-4-6",
        max_tokens=300,
        system_prompt=(
            "You are a helpful voice assistant. Keep responses concise and "
            "conversational — 2-3 sentences max unless asked for detail. "
            "Speak naturally. Never use markdown or formatting."
        ),
    )

    tts_config = TTSConfig(
        # Use ElevenLabs if key available, otherwise free Edge TTS
        provider="elevenlabs" if os.getenv("ELEVENLABS_API_KEY") else "edge",
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", ""),
    )

    # --- Build and run ---
    pipeline = VoiceAgentPipeline(
        vad_config=vad_config,
        stt_config=stt_config,
        llm_config=llm_config,
        tts_config=tts_config,
    )

    print("=" * 50)
    print("  VOICE AGENT")
    print("=" * 50)
    print(f"  STT:  {'Deepgram' if stt_config.api_key else 'Whisper (offline)'}")
    print(f"  LLM:  Claude ({llm_config.model})")
    print(f"  TTS:  {tts_config.provider}")
    print("=" * 50)

    asyncio.run(pipeline.run())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Voice agent stopped.")