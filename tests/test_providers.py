"""Deepgram, ElevenLabs and Edge clients against local stand-ins."""

import asyncio
import json
import shutil
import subprocess
import sys
import time
import types

import pytest
import websockets
from aiohttp import web

from src.stt import DeepgramSTT, STTConfig
from src.tts import EdgeTTS, ElevenLabsTTS, TTSConfig


def test_deepgram_returns_as_soon_as_server_closes(monkeypatch):
    seen = {}

    async def server(ws):
        seen["auth"] = ws.request.headers["Authorization"]
        seen["audio"] = await ws.recv()
        seen["end"] = json.loads(await ws.recv())
        for text, final in (("hel", False), ("hello", True)):
            await ws.send(json.dumps({
                "type": "Results",
                "is_final": final,
                "channel": {"alternatives": [{"transcript": text}]},
            }))

    async def go():
        async with websockets.serve(server, "127.0.0.1", 0) as s:
            port = s.sockets[0].getsockname()[1]
            monkeypatch.setattr(STTConfig, "ws_url", f"ws://127.0.0.1:{port}")
            async with DeepgramSTT(STTConfig(api_key="k")).connect() as session:
                await session.send_audio(b"pcm")
                await session.finish()
                return [r async for r in session.transcripts()]

    start = time.monotonic()
    results = asyncio.run(go())
    assert time.monotonic() - start < 2
    assert [r["text"] for r in results if r["is_final"]] == ["hello"]
    assert seen == {"auth": "Token k", "audio": b"pcm", "end": {"type": "CloseStream"}}


@pytest.mark.parametrize("status", [200, 401])
def test_elevenlabs_requests_pcm_and_reports_errors(monkeypatch, status):
    async def handler(request):
        assert request.query["output_format"] == "pcm_24000"
        return web.Response(status=status, body=b"\x01\x02" * 100)

    async def go():
        app = web.Application()
        app.router.add_post("/v1/text-to-speech/{voice}/stream", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setattr(ElevenLabsTTS, "BASE_URL", f"http://127.0.0.1:{port}")
        try:
            tts = ElevenLabsTTS(TTSConfig(elevenlabs_api_key="k"))
            return b"".join([c async for c in tts.synthesize_stream("hi")])
        finally:
            await runner.cleanup()

    if status == 200:
        assert asyncio.run(go()) == b"\x01\x02" * 100
    else:
        with pytest.raises(RuntimeError, match="401"):
            asyncio.run(go())


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_edge_tts_decodes_mp3_to_pcm(monkeypatch):
    mp3 = subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "sine=duration=2", "-f", "mp3", "pipe:1"],
        capture_output=True, check=True,
    ).stdout

    class Communicate:
        def __init__(self, text, voice): pass

        async def stream(self):
            for i in range(0, len(mp3), 720):
                yield {"type": "audio", "data": mp3[i : i + 720]}

    monkeypatch.setitem(
        sys.modules, "edge_tts", types.SimpleNamespace(Communicate=Communicate)
    )

    async def go():
        tts = EdgeTTS(TTSConfig())
        return b"".join([c async for c in tts.synthesize_stream("hi")])

    assert len(asyncio.run(go())) / 2 / 24000 == pytest.approx(2, abs=0.2)
