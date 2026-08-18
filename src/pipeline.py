"""
Main voice agent pipeline.

This is where everything connects:
    Mic -> VAD -> STT -> LLM (streaming) -> TTS (streaming) -> Speaker
                                                ↑
                                        Interruption handling

The key insight: everything runs concurrently via asyncio.
We don't wait for STT to finish before starting LLM, etc.
"""

import asyncio
import time
from .state import AgentContext, AgentState
from .audio_capture import VoiceActivityDetector, VADConfig, audio_bytes_to_wav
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
    ):
        self.ctx = AgentContext()
        self.vad = VoiceActivityDetector(vad_config or VADConfig())
        self.stt = DeepgramSTT(stt_config)
        self.llm = LLMClient(llm_config)
        self.tts_provider = get_tts_provider(tts_config or TTSConfig())
        self.player = AudioPlayer()

        # Queues connecting pipeline stages
        self._sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()

        # Use offline STT as fallback if no Deepgram key
        self._use_offline_stt = not (stt_config and stt_config.api_key)
        if self._use_offline_stt:
            try:
                self._offline_stt = OfflineSTT()
                print("Using offline Whisper STT (no Deepgram key found)")
            except ImportError:
                print("WARNING: No STT available. Set DEEPGRAM_API_KEY or install openai-whisper")

    async def run(self) -> None:
        """Main loop: listen -> process -> speak -> repeat."""
        print("\n🎤 Voice Agent Ready — speak to begin\n")
        self.ctx.transition(AgentState.LISTENING)

        try:
            await self._audio_loop()
        except KeyboardInterrupt:
            print("\nShutting down...")

    async def _audio_loop(self) -> None:
        """
        Core audio loop using PyAudio.

        This runs in a thread because PyAudio is synchronous,
        but we bridge to async via queues.
        """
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
                # Read audio chunk (blocking — but chunk is only 30ms)
                audio_data = await asyncio.get_event_loop().run_in_executor(
                    None, stream.read, config.chunk_size, False
                )

                # Feed to VAD
                event = self.vad.process_chunk(audio_data)

                if event["event"] == "speech_start":
                    print("🗣️  Speech detected...")
                    if self.ctx.state == AgentState.SPEAKING:
                        # User interrupted the agent!
                        await self._handle_interruption()
                    if self.ctx.state != AgentState.LISTENING:
                        try:
                            self.ctx.transition(AgentState.LISTENING)
                        except ValueError:
                            pass

                elif event["event"] == "speech_end":
                    print("⏸️  Speech ended, processing...")
                    self.ctx.user_stop_speaking_ts = time.time()
                    self.ctx.transition(AgentState.PROCESSING)

                    # Process the utterance
                    await self._process_utterance(event["audio"])

                    # Back to listening
                    if self.ctx.state != AgentState.LISTENING:
                        try:
                            self.ctx.transition(AgentState.LISTENING)
                        except ValueError:
                            pass
                    self.vad.reset()

        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    async def _process_utterance(self, audio_bytes: bytes) -> None:
        """
        Full pipeline for one user utterance:
        STT -> LLM (streaming) -> TTS (streaming) -> Speaker
        """
        # Step 1: Speech to text
        user_text = await self._transcribe(audio_bytes)
        if not user_text:
            print("  (empty transcript, ignoring)")
            return

        print(f"  📝 User: {user_text}")
        self.ctx.add_user_turn(user_text)

        # Step 2: LLM streaming -> sentence queue -> TTS -> speaker
        # These run concurrently
        llm_task = asyncio.create_task(
            self.llm.stream_response(
                messages=self.ctx.get_messages_for_llm(),
                on_sentence=self._sentence_queue,
            )
        )

        tts_task = asyncio.create_task(self._tts_loop())

        # Wait for LLM to finish generating
        full_response = await llm_task
        # Wait for TTS to finish playing
        await tts_task

        print(f"  🤖 Agent: {full_response}")
        if self.ctx.ttfb_ms:
            print(f"  ⚡ TTFB: {self.ctx.ttfb_ms:.0f}ms")

        self.ctx.add_assistant_turn(full_response)

    async def _transcribe(self, audio_bytes: bytes) -> str:
        """Convert audio to text using available STT."""
        if self._use_offline_stt:
            # Run Whisper in executor (it's CPU-bound)
            return await asyncio.get_event_loop().run_in_executor(
                None, self._offline_stt.transcribe, audio_bytes
            )
        else:
            # Use Deepgram streaming
            wav_bytes = audio_bytes_to_wav(audio_bytes, self.vad.config)
            final_text = ""
            async with self.stt.connect() as session:
                await session.send_audio(wav_bytes)
                async for result in session.transcripts():
                    if result["is_final"]:
                        final_text += " " + result["text"]
            return final_text.strip()

    async def _tts_loop(self) -> None:
        """
        Read sentences from the queue, synthesize, and play.
        This runs concurrently with LLM generation.
        """
        first_sentence = True

        while True:
            sentence = await self._sentence_queue.get()
            if sentence is None:
                break  # LLM done

            if self.ctx.state == AgentState.INTERRUPTED:
                # Drain remaining sentences without playing
                continue

            # Transition to speaking on first sentence
            if first_sentence:
                try:
                    self.ctx.transition(AgentState.SPEAKING)
                except ValueError:
                    pass
                first_sentence = False

            # Synthesize and play
            audio_queue = await self.tts_provider.synthesize_stream(sentence)

            # Track timing
            if self.ctx.first_audio_byte_ts is None:
                self.ctx.first_audio_byte_ts = time.time()

            self.ctx.spoken_tts_text += sentence + " "
            await self.player.play_stream(audio_queue)

            if self.ctx.state == AgentState.INTERRUPTED:
                break

        # Reset timing for next turn
        self.ctx.first_audio_byte_ts = None
        self.ctx.spoken_tts_text = ""

    async def _handle_interruption(self) -> None:
        """
        User started speaking while agent was talking.
        
        Steps:
        1. Stop audio playback immediately
        2. Record what was actually spoken vs what was queued
        3. Update conversation history accordingly
        4. Transition to listening for the new input
        """
        print("  ⚡ INTERRUPTED — stopping playback")
        self.player.stop()

        # What was actually spoken before interruption
        spoken = self.ctx.spoken_tts_text.strip()

        self.ctx.transition(AgentState.INTERRUPTED)

        # Drain the sentence queue
        while not self._sentence_queue.empty():
            try:
                self._sentence_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        # Update the last assistant turn to reflect what was actually said
        if self.ctx.history and self.ctx.history[-1].role == "assistant":
            self.ctx.history[-1].spoken_content = spoken
            print(f"  (agent only said: '{spoken}')")

        self.ctx.spoken_tts_text = ""
