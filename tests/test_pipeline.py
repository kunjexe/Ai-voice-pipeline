"""Pipeline tests. No mic, speaker, network or API keys needed."""

import asyncio
import sys
import time
import types

import pytest

from src import pipeline as pl
from src.state import AgentState
from src.stt import STTConfig

START, END, QUIET = b"start", b"end", b"quiet"


class FakeVAD:
    def __init__(self, config):
        self.config = config

    def reset(self):
        pass

    def process_chunk(self, chunk):
        if chunk == START:
            return {"event": "speech_start"}
        if chunk == END:
            return {"event": "speech_end", "audio": b"AUDIO"}
        return {"event": "none"}


class FakeLLM:
    def __init__(self, config=None):
        self.calls = []
        self.error = None

    async def stream_response(self, messages, on_sentence):
        self.calls.append(messages)
        if self.error:
            raise self.error
        for s in ("One.", "Two.", "Three."):
            await on_sentence.put(s)
        await on_sentence.put(None)
        return "One. Two. Three."


class FakeTTS:
    async def synthesize_stream(self, text):
        for _ in range(5):
            yield b"\x00\x01\x02"  # odd length: splits samples across chunks


class FakeSpeaker:
    """Stands in for both the PyAudio object and its output stream."""

    written = []

    def open(self, **kwargs):
        return self

    def write(self, data):
        assert len(data) % 2 == 0
        time.sleep(0.01)
        FakeSpeaker.written.append(data)

    def stop_stream(self): pass
    def close(self): pass
    def terminate(self): pass


@pytest.fixture
def agent(monkeypatch):
    FakeSpeaker.written = []
    monkeypatch.setitem(
        sys.modules, "pyaudio", types.SimpleNamespace(PyAudio=FakeSpeaker, paInt16=8)
    )
    monkeypatch.setattr(pl, "VoiceActivityDetector", FakeVAD)
    monkeypatch.setattr(pl, "LLMClient", FakeLLM)
    monkeypatch.setattr(pl, "get_tts_provider", lambda config: FakeTTS())
    agent = pl.VoiceAgentPipeline(stt_config=STTConfig(api_key="test"))

    async def transcribe(audio):
        return "hello"

    agent._transcribe = transcribe
    agent.ctx.transition(AgentState.LISTENING)
    return agent


async def speak(agent):
    await agent._handle_audio(START)
    await agent._handle_audio(END)


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.001)


def test_full_turn_reports_latency(agent, capsys):
    async def go():
        await speak(agent)
        await agent._turn_task

    asyncio.run(go())
    assert agent.ctx.state == AgentState.LISTENING
    assert agent.ctx.get_messages_for_llm() == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "One. Two. Three."},
    ]
    assert "TTFB:" in capsys.readouterr().out


def test_interrupting_stops_playback_and_records_only_what_was_said(agent):
    async def go():
        await speak(agent)
        await until(lambda: "Two." in agent.ctx.spoken_tts_text)
        await agent._handle_audio(START)
        assert agent.ctx.state == AgentState.LISTENING
        written = len(FakeSpeaker.written)
        await asyncio.sleep(0.05)
        assert len(FakeSpeaker.written) == written

        await agent._handle_audio(END)
        await agent._turn_task

    asyncio.run(go())
    assert agent.llm.calls[1] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "One. Two."},
        {"role": "user", "content": "hello"},
    ]


def test_speech_cut_off_before_transcription_is_kept(agent):
    heard = []

    async def transcribe(audio):
        heard.append(audio)
        await asyncio.sleep(0.02)
        return "hello"

    agent._transcribe = transcribe

    async def go():
        await speak(agent)
        await until(lambda: heard)
        await speak(agent)
        await agent._turn_task

    asyncio.run(go())
    assert heard == [b"AUDIO", b"AUDIOAUDIO"]


def test_no_interruptions_ignores_mic_while_speaking(agent):
    agent.allow_interruptions = False

    async def go():
        await speak(agent)
        await until(lambda: agent.ctx.state == AgentState.SPEAKING)
        await agent._handle_audio(START)
        await agent._turn_task

    asyncio.run(go())
    assert agent.ctx.history[-1].content == "One. Two. Three."


def test_failed_turn_does_not_end_the_session(agent, capsys):
    agent.llm.error = RuntimeError("api down")

    async def go():
        await speak(agent)
        await agent._turn_task
        agent.llm.error = None
        await speak(agent)
        await agent._turn_task

    asyncio.run(go())
    assert "api down" in capsys.readouterr().out
    assert agent.ctx.history[-1].role == "assistant"
