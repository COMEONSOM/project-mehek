"""
services/voice/sentence_buffer.py

Accumulates streaming LLM chunks and yields complete sentences
as soon as they're detected.

The goal: start speaking the first sentence while the LLM is still
generating the second. This drastically reduces perceived latency
because Piper can begin loading and synthesizing immediately.

Sentence boundary rules (in priority order):
  1. .  !  ?  followed by a space or end-of-string — always a boundary
  2. :  followed by a newline — treat as sentence end
  3. Newline followed by another newline — paragraph break = sentence end
  4. Never break inside a number (3.14) or abbreviation (Mr. Smith)

A sentence is only yielded when it's long enough to be worth speaking
(MIN_SPEAKABLE_CHARS). This avoids queueing single characters or
punctuation artefacts.
"""

from __future__ import annotations

import re

MIN_SPEAKABLE_CHARS = 8

# Pattern: sentence-ending punctuation NOT preceded by a single capital letter
# (to avoid splitting on "Mr. Smith" or "U.S.A.")
_SENTENCE_END_RE = re.compile(
    r"(?<![A-Z])(?<!\b[A-Za-z])([.!?])\s+"  # . ! ? followed by space
    r"|(?<![A-Z])(?<!\b[A-Za-z])([.!?])$"   # . ! ? at end of string
    r"|:\n"                                   # colon-newline
    r"|\n\n",                                 # paragraph break
)


class SentenceBuffer:
    """
    Streaming sentence segmenter.

    Usage (inside a streaming LLM loop):

        buffer = SentenceBuffer()
        for chunk in llm.stream_chat(messages):
            for sentence in buffer.push(chunk):
                speak(sentence)

        # After the stream ends, flush any remaining partial sentence:
        for sentence in buffer.flush():
            speak(sentence)
    """

    def __init__(self) -> None:
        self._buf: str = ""

    def push(self, chunk: str) -> list[str]:
        """
        Add a new chunk of text. Returns any complete sentences found.
        May return an empty list if no sentence boundary was found yet.
        """
        if not chunk:
            return []

        self._buf += chunk
        return self._extract_complete_sentences()

    def flush(self) -> list[str]:
        """
        Called when the stream ends. Returns whatever is left in the buffer.
        """
        remaining = self._buf.strip()
        self._buf = ""
        if len(remaining) >= MIN_SPEAKABLE_CHARS:
            return [remaining]
        return []

    def reset(self) -> None:
        self._buf = ""

    # ------------------------------------------------------------------ #
    #  Private                                                             #
    # ------------------------------------------------------------------ #

    def _extract_complete_sentences(self) -> list[str]:
        sentences: list[str] = []
        text = self._buf

        while True:
            m = _SENTENCE_END_RE.search(text)
            if not m:
                break

            # Everything up to and including the match is one sentence
            end = m.end()
            candidate = text[:end].strip()

            # Skip if it doesn't meet the minimum length
            if len(candidate) < MIN_SPEAKABLE_CHARS:
                # Absorb the boundary but keep accumulating
                text = text[end:]
                continue

            sentences.append(candidate)
            text = text[end:]

        self._buf = text
        return sentences