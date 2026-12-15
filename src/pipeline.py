"""
Main voice agent pipeline.

This is where everything connects:
    Mic -> VAD -> STT -> LLM (streaming) -> TTS (streaming) -> Speaker
                                                ↑
                                        Interruption handling

The mic loop never stops: each turn runs as its own task next to it, and
interrupting the agent means cancelling that task. Within a turn, TTS speaks
the first sentence while the LLM is still generating the rest.
"""

import asyncio
import time
from .state import AgentContext, AgentState
from .audio_capture import VoiceActivityDetector, VADConfig
from .stt import DeepgramSTT, STTConfig, OfflineSTT
from .llm import LLMClient, LLMConfig
from .tts import get_tts_provider, TTSConfig, AudioPlayer


class VoiceAgentPipeline:
    def __init__(
        self,
        vad_config: VADConfig | None = None,
        stt_config: STTConfig | None = None,
        llm_config: LLMConfig | None = None,
        tts_config: TTSConfig | None = None,
        allow_interruptions: bool = True,
    ):
        tts_config = tts_config or TTSConfig()
        self.ctx = AgentContext()
        self.vad = VoiceActivityDetector(vad_config or VADConfig())
        self.stt = DeepgramSTT(stt_config)
        self.llm = LLMClient(llm_config)
        self.tts_provider = get_tts_provider(tts_config)
        self.player = AudioPlayer(tts_config.sample_rate)
        self.allow_interruptions = allow_interruptions

        # The turn being processed or spoken. It runs alongside the mic loop,
        # so we can still hear the user while the agent talks.
        self._turn_task: asyncio.Task | None = None
        # Audio from a turn cut off before it was transcribed
        self._carry_audio = b""

        # Use offline STT as fallback if no Deepgram key
        self._use_offline_stt = not self.stt.config.api_key
        if self._use_offline_stt:
            self._offline_stt = OfflineSTT()
            print("Using offline Whisper STT (no Deepgram key found)")

    async def run(self) -> None:
        """Main loop: listen -> process -> speak -> repeat."""
        print("\n🎤 Voice Agent Ready — speak to begin\n")
        self.ctx.transition(AgentState.LISTENING)
        await self._audio_loop()

    async def _audio_loop(self) -> None:
        """Read the mic forever. PyAudio blocks, so reads run in a thread."""
        import pyaudio

        p = pyaudio.PyAudio()
        config = self.vad.config

        stream = p.open(
            format=pyaudio.paInt16,
            channels=config.channels,
            rate=config.sample_rate,
            input=True,
            frames_per_buffer=config.chunk_size,
        )

        print("Listening... (Ctrl+C to stop)\n")

        try:
            while True:
                audio_data = await asyncio.get_running_loop().run_in_executor(
                    None, stream.read, config.chunk_size, False
                )
                await self._handle_audio(audio_data)
        finally:
            await self._cancel_turn()
            stream.stop_stream()
            stream.close()
            p.terminate()

    async def _handle_audio(self, audio_data: bytes) -> None:
        """Feed one mic chunk to the VAD and act on speech start/end."""
        turn_active = self._turn_task is not None and not self._turn_task.done()
        if turn_active and not self.allow_interruptions:
            return

        event = self.vad.process_chunk(audio_data)

        if event["event"] == "speech_start":
            print("🗣️  Speech detected...")
            if turn_active:
                await self._handle_interruption()

        elif event["event"] == "speech_end":
            print("⏸️  Speech ended, processing...")
            self.vad.reset()
            self.ctx.start_turn()
            self.ctx.transition(AgentState.PROCESSING)
            self._turn_task = asyncio.create_task(
                self._process_utterance(event["audio"])
            )

    async def _process_utterance(self, audio_bytes: bytes) -> None:
        """
        Full pipeline for one user utterance:
        STT -> LLM (streaming) -> TTS (streaming) -> Speaker
        """
        try:
            # Step 1: Speech to text
            audio_bytes = self._carry_audio + audio_bytes
            self._carry_audio = audio_bytes  # kept if we're cut off mid-STT
            user_text = await self._transcribe(audio_bytes)
            self._carry_audio = b""
            self.ctx.stt_done_ts = time.time()

            if not user_text:
                print("  (empty transcript, ignoring)")
            else:
                print(f"  📝 User: {user_text}")
                self.ctx.add_user_turn(user_text)
                await self._respond()
        except Exception as e:
            # One failed turn shouldn't end the session
            self._carry_audio = b""
            errors = e.exceptions if isinstance(e, ExceptionGroup) else [e]
            for error in errors:
                print(f"  ❌ Turn failed: {type(error).__name__}: {error}")

        # Not reached when interrupted: _handle_interruption sets the state
        self.ctx.transition(AgentState.LISTENING)

    async def _respond(self) -> None:
        """Generate and speak a reply, recording in history what was said."""
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        full_response = None
        try:
            # If either side fails, or we're cancelled, both are stopped
            async with asyncio.TaskGroup() as tg:
                llm_task = tg.create_task(
                    self.llm.stream_response(
                        messages=self.ctx.get_messages_for_llm(),
                        on_sentence=sentences,
                    )
                )
                tg.create_task(self._tts_loop(sentences))
            full_response = llm_task.result()
            print(f"  🤖 Agent: {full_response}")
        finally:
            if full_response:
                self.ctx.add_assistant_turn(full_response)
            elif spoken := self.ctx.spoken_tts_text.strip():
                # Cut short: only record what the user heard
                self.ctx.add_assistant_turn(spoken, spoken_text=spoken)
                print(f"  (agent only said: '{spoken}')")

    async def _transcribe(self, audio_bytes: bytes) -> str:
        """Convert audio to text using available STT."""
        if self._use_offline_stt:
            # Run Whisper in executor (it's CPU-bound)
            return await asyncio.get_running_loop().run_in_executor(
                None, self._offline_stt.transcribe, audio_bytes
            )

        final_text = []
        async with self.stt.connect() as session:
            await session.send_audio(audio_bytes)
            await session.finish()
            async for result in session.transcripts():
                if result["is_final"]:
                    final_text.append(result["text"])
        return " ".join(final_text)

    async def _tts_loop(self, sentences: asyncio.Queue[str | None]) -> None:
        """
        Read sentences from the queue, synthesize, and play.
        This runs concurrently with LLM generation.
        """
        while (sentence := await sentences.get()) is not None:
            if self.ctx.first_sentence_ts is None:
                self.ctx.first_sentence_ts = time.time()

            await self.player.play_stream(
                self.tts_provider.synthesize_stream(sentence),
                on_start=lambda: self._on_sentence_start(sentence),
            )

    def _on_sentence_start(self, sentence: str) -> None:
        """Called as each sentence starts coming out of the speaker."""
        self.ctx.spoken_tts_text += sentence + " "
        if self.ctx.first_audio_byte_ts is None:
            self.ctx.first_audio_byte_ts = time.time()
            self.ctx.transition(AgentState.SPEAKING)
            print(f"  ⚡ {self.ctx.latency_report()}")

    async def _cancel_turn(self) -> None:
        """Stop the current turn and wait until it has cleaned up."""
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
            await asyncio.wait([self._turn_task])

    async def _handle_interruption(self) -> None:
        """
        User started speaking before the agent was done.

        Cancelling the turn stops the LLM, TTS and playback together, and
        _respond() records what was actually spoken.
        """
        await self._cancel_turn()
        if self.ctx.state == AgentState.SPEAKING:
            print("  ⚡ INTERRUPTED — stopped playback")
            self.ctx.transition(AgentState.INTERRUPTED)
        if self.ctx.state != AgentState.LISTENING:
            self.ctx.transition(AgentState.LISTENING)
