"""
LLM reasoning component using Claude API with streaming.

Key design decisions:
    - Stream tokens so TTS can start before full response is generated
    - Buffer tokens into sentence-sized chunks for natural TTS
    - Support tool/function calling for mid-conversation actions
"""

import asyncio
import os
import re
from dataclasses import dataclass, field
from anthropic import AsyncAnthropic


@dataclass
class LLMConfig:
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 300  # Keep responses short for voice — nobody wants a 2-min monologue
    temperature: float = 0.7
    system_prompt: str = (
        "You are a helpful voice assistant. Keep responses concise and conversational — "
        "2-3 sentences max unless the user asks for detail. "
        "Speak naturally, as if in a real conversation. "
        "Never use markdown, bullet points, or formatting — you're being spoken aloud. "
        "Don't say 'Sure!' or 'Of course!' at the start of every response."
    )


# Sentence boundary pattern — split on . ! ? followed by space or end
# But don't split on abbreviations like Mr. Dr. U.S. etc.
SENTENCE_BOUNDARY = re.compile(r'[.!?](?=\s|$)')

class LLMClient:
    """
    Streaming LLM client that yields sentence-sized chunks.

    Why sentences, not words?
        - TTS sounds terrible with single words — pauses between each
        - Full response is too slow — waiting for everything
        - Sentences are the natural unit of speech
    """

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self.client = AsyncAnthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        )
        # Tools the agent can call
        self.tools: list[dict] = []

    def register_tool(self, tool_def: dict) -> None:
        """Register a tool the LLM can call."""
        self.tools.append(tool_def)

    async def stream_response(
        self,
        messages: list[dict],
        on_sentence: asyncio.Queue | None = None,
    ) -> str:
        """
        Stream a response from Claude, yielding sentence-sized chunks.

        Args:
            messages: conversation history
            on_sentence: queue to push completed sentences to (for TTS)

        Returns:
            Full response text
        """
        full_text = ""
        buffer = ""

        kwargs = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": self.config.system_prompt,
            "messages": messages,
        }
        if self.tools:
            kwargs["tools"] = self.tools

        async with self.client.messages.stream(**kwargs) as stream:
            async for event in stream:
                if event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        token = event.delta.text
                        buffer += token
                        full_text += token

                        # Check if buffer contains a complete sentence
                        sentences = split_into_sentences(buffer)
                        if len(sentences) > 1:
                            # All but the last are complete sentences
                            for sentence in sentences[:-1]:
                                sentence = sentence.strip()
                                if sentence and on_sentence:
                                    await on_sentence.put(sentence)
                            # Keep the incomplete last part in buffer
                            buffer = sentences[-1]

                    elif event.delta.type == "input_json_delta":
                        # Tool use — handle in the pipeline
                        pass

                elif event.type == "content_block_stop":
                    pass

        # Flush remaining buffer
        if buffer.strip() and on_sentence:
            await on_sentence.put(buffer.strip())

        # Signal end of response
        if on_sentence:
            await on_sentence.put(None)  # sentinel

        return full_text


def split_into_sentences(text: str) -> list[str]:
    """
    Split text on sentence boundaries.
    Returns list where all but last element are complete sentences.
    """
    # Split on . ! ? followed by space or end of string
    parts = re.split(r'([.!?])\s+', text)

    if len(parts) <= 1:
        return [text]

    # Re-join punctuation with its sentence
    sentences = []
    i = 0
    while i < len(parts):
        if i + 1 < len(parts) and parts[i + 1] in '.!?':
            sentences.append(parts[i] + parts[i + 1])
            i += 2
        else:
            sentences.append(parts[i])
            i += 1

    return [s for s in sentences if s.strip()]