"""
Voice agent state machine.

States:
    IDLE       — waiting, not listening
    LISTENING  — VAD active, capturing user speech
    PROCESSING — user stopped speaking, STT finalized, LLM generating
    SPEAKING   — TTS audio playing back to user
    INTERRUPTED — user spoke while agent was speaking, flushing buffers
"""

from enum import Enum
import asyncio
import time
from dataclasses import dataclass, field


class AgentState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


# Allowed transitions — key: from_state, value: set of valid to_states
VALID_TRANSITIONS: dict[AgentState, set[AgentState]] = {
    AgentState.IDLE: {AgentState.LISTENING},
    AgentState.LISTENING: {AgentState.PROCESSING, AgentState.IDLE},
    AgentState.PROCESSING: {AgentState.SPEAKING, AgentState.LISTENING, AgentState.IDLE},
    AgentState.SPEAKING: {AgentState.INTERRUPTED, AgentState.LISTENING, AgentState.IDLE},
    AgentState.INTERRUPTED: {AgentState.PROCESSING, AgentState.LISTENING, AgentState.IDLE},
}


@dataclass
class ConversationTurn:
    role: str  # "user" or "assistant"
    content: str
    timestamp: float = field(default_factory=time.time)
    # For assistant turns: what was actually spoken vs what was generated
    spoken_content: str | None = None  # filled if interrupted


@dataclass
class AgentContext:
    """Mutable state for the entire agent session."""

    state: AgentState = AgentState.IDLE
    history: list[ConversationTurn] = field(default_factory=list)

    # Timing metrics
    user_stop_speaking_ts: float | None = None
    first_audio_byte_ts: float | None = None

    # Audio buffer for current TTS playback (needed for interruption)
    pending_tts_text: str = ""
    spoken_tts_text: str = ""

    # Event for signaling components
    _state_change_event: asyncio.Event = field(default_factory=asyncio.Event)

    def transition(self, new_state: AgentState) -> None:
        if new_state not in VALID_TRANSITIONS.get(self.state, set()):
            raise ValueError(
                f"Invalid transition: {self.state.value} -> {new_state.value}"
            )
        old = self.state
        self.state = new_state
        self._state_change_event.set()
        self._state_change_event = asyncio.Event()
        print(f"  [{old.value}] -> [{new_state.value}]")

    async def wait_for_state_change(self) -> AgentState:
        await self._state_change_event.wait()
        return self.state

    def add_user_turn(self, text: str) -> None:
        self.history.append(ConversationTurn(role="user", content=text))

    def add_assistant_turn(self, full_text: str, spoken_text: str | None = None) -> None:
        self.history.append(
            ConversationTurn(
                role="assistant",
                content=full_text,
                spoken_content=spoken_text,
            )
        )

    def get_messages_for_llm(self) -> list[dict]:
        """Build message list for the LLM API call."""
        messages = []
        for turn in self.history:
            if turn.role == "assistant" and turn.spoken_content is not None:
                # If interrupted, only include what was actually spoken
                messages.append({"role": "assistant", "content": turn.spoken_content})
            else:
                messages.append({"role": turn.role, "content": turn.content})
        return messages

    @property
    def ttfb_ms(self) -> float | None:
        """Time to first byte in milliseconds."""
        if self.user_stop_speaking_ts and self.first_audio_byte_ts:
            return (self.first_audio_byte_ts - self.user_stop_speaking_ts) * 1000
        return None
