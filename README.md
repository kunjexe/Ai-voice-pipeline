# 🎙️ Real-Time Voice AI Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A low-latency, real-time voice assistant built from scratch — no wrapper libraries, no black-box APIs. Streams audio through a fully async pipeline: **Mic → VAD → STT → LLM → TTS → Speaker**, with interruption handling and latency tracking.

Built as a deep-dive into AI engineering beyond RAG and chatbots.

## Architecture

```
┌──────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│   Mic    │───▶│  Silero  │───▶│ Whisper/ │───▶│  Claude  │───▶│Edge TTS │
│ (16kHz)  │    │   VAD    │    │ Deepgram │    │(streaming│    │(MP3→PCM)│
└──────────┘    └─────────┘    └─────────┘    │ sentences│    └────┬────┘
                     │                         └─────────┘         │
                     │              ┌──────────────────────────────┘
                     ▼              ▼
              ┌─────────────────────────┐
              │   Interruption Handler  │
              │  (state machine, queue  │
              │   flush, history patch) │
              └─────────────────────────┘
```

Each reply streams. TTS starts speaking the first sentence while the LLM is still generating the rest.

## Key Engineering Decisions

- **Sentence-level TTS buffering** — tokens are accumulated into complete sentences before being sent to TTS. Single words sound choppy; full responses add latency. Sentences are the natural unit of speech.
- **State machine with guarded transitions** — five states (IDLE, LISTENING, PROCESSING, SPEAKING, INTERRUPTED) with explicit valid transitions. Prevents impossible states like speaking while processing.
- **Interruption-aware history** — when the user interrupts, only what was actually spoken is recorded in conversation history, not the full generated response. The LLM gets accurate context.
- **Pre-speech audio buffer** — 300ms ring buffer captures audio before VAD triggers, so word beginnings aren't clipped.

## Features

- Real-time voice conversation with Claude
- Voice Activity Detection (Silero VAD v6)
- Streaming STT (Whisper offline / Deepgram streaming)
- Streaming LLM responses with sentence chunking
- Text-to-Speech (Edge TTS free / ElevenLabs)
- Interruption handling with state machine
- Browser-based UI via WebSocket
- Per-turn latency metrics (STT, LLM, TTS breakdown)

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| VAD | Silero VAD v6 | Lightweight, runs on CPU, 512-sample chunks |
| STT | OpenAI Whisper / Deepgram | Whisper for free local dev, Deepgram for production latency |
| LLM | Claude (Anthropic) | Streaming API, strong instruction following |
| TTS | Edge TTS / ElevenLabs | Edge is free for dev, ElevenLabs for production |
| Server | FastAPI + WebSocket | Async-native, built-in WebSocket support |
| Frontend | Vanilla JS + Web Audio API | No build step, direct mic access |
| Audio | PyAudio + ffmpeg | PyAudio for capture/playback, ffmpeg for format conversion |

## Getting Started

### Local (CLI mode)

```bash
# Clone
git clone https://github.com/kunjexe/Ai-voice-pipeline.git
cd Ai-voice-pipeline

# Setup
brew install portaudio ffmpeg        # macOS
python3 -m venv venv                 # Python 3.11+
source venv/bin/activate
pip install -r requirements.txt

# Configure
echo "ANTHROPIC_API_KEY=your-key-here" > .env

# Run (use headphones, or the agent hears itself and interrupts its own reply)
python main.py
python main.py --no-interruptions    # for speakers: no interrupting mid-reply

# Test (no API keys or mic needed)
pip install pytest
python -m pytest
```

### Browser mode

```bash
pip install fastapi uvicorn[standard]
uvicorn server:app --reload --port 8000
# Open http://localhost:8000
```

### Deploy (Railway)

```bash
# Push to GitHub, then:
# 1. railway.app → New Project → Deploy from GitHub
# 2. Add env var: ANTHROPIC_API_KEY
# 3. Deploy
```

## Project Structure

```
├── main.py                # CLI entry point
├── server.py              # FastAPI WebSocket server
├── frontend/
│   └── index.html         # Browser UI
├── src/
│   ├── state.py           # State machine + conversation context
│   ├── audio_capture.py   # Mic input + Silero VAD
│   ├── stt.py             # Speech-to-text (Whisper / Deepgram)
│   ├── llm.py             # Claude streaming + sentence chunking
│   ├── tts.py             # Text-to-speech (Edge / ElevenLabs)
│   └── pipeline.py        # Async pipeline orchestrator
├── Dockerfile
├── railway.toml
└── requirements-server.txt
```

## Latency Breakdown

| Stage | Free Stack | Production Stack |
|-------|-----------|-----------------|
| VAD | ~1ms | ~1ms |
| STT | ~2-3s (Whisper) | ~300ms (Deepgram) |
| LLM | ~800ms TTFB | ~800ms TTFB |
| TTS | ~500ms (Edge) | ~200ms (ElevenLabs) |
| **Total** | **~3-4s** | **~1.3s** |

## How Interruption Handling Works

1. User starts speaking while agent is talking
2. TTS playback stops immediately
3. LLM generation and speech synthesis are cancelled
4. Conversation history is patched — only the sentences that started playing are recorded
5. Agent transitions to LISTENING for the new input

This is the hardest part of voice AI and where most implementations break.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Claude API key |
| `DEEPGRAM_API_KEY` | No | Streaming STT (falls back to Whisper) |
| `ELEVENLABS_API_KEY` | No | Premium TTS (falls back to Edge TTS) |

## License

MIT
