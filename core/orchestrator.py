from __future__ import annotations

import re
import time
from threading import Event

from services.ai.llm import get_default_client
from services.memory.memory_manager import MemoryManager
from services.memory.session_memory import SessionMemory
from services.voice.barge_in import BargeInMonitor
from services.voice.microphone import MicrophoneRecorder
from services.voice.sentence_buffer import SentenceBuffer
from services.voice.speaker import PlaybackHandle, Speaker
from services.voice.speech_formatter import SpeechFormatter
from services.voice.speech_queue import SpeechQueue
from services.voice.speech_to_text import SpeechToText
from services.voice.text_to_speech import PiperTTS
from services.voice.utterance_detector import UtteranceDetector
from services.voice.wakeword import WakeWordDetector


class Mehek:
    EXIT_COMMANDS = (
        "goodbye",
        "bye",
        "exit",
        "quit",
        "shutdown",
        "stop listening",
        "finish now",
        "end conversation",
        "close yourself",
        "terminate session",
        "go offline",
        "sleep now",
    )

    MAX_HISTORY_MESSAGES = 20
    SUMMARY_REFRESH_TURNS = 10
    TEXT_REVEAL_TICK_SECONDS = 0.03
    MAX_CONTINUATION_ATTEMPTS = 4

    def __init__(self) -> None:
        self.recorder = MicrophoneRecorder()
        self.stt = SpeechToText()
        self.llm = get_default_client()
        self.memory = MemoryManager()
        self.session_memory = SessionMemory()

        self.tts = PiperTTS()
        self.speaker = Speaker(self.tts)
        self.speech_queue = SpeechQueue(self.speaker)

        self.formatter = SpeechFormatter()
        self.wakeword = WakeWordDetector(self.recorder, self.stt)
        self._reply_cancelled = Event()
        self._barge_in = BargeInMonitor(on_interrupt=self._handle_barge_in)

        self.history: list[dict[str, str]] = []
        self.turn_count = 0

    # ------------------------------------------------------------------ #
    # Public entry points                                                #
    # ------------------------------------------------------------------ #

    def run_once(self) -> None:
        activation = self.wakeword.wait_for_activation()
        text = activation.remainder.strip()
        if not text:
            text = self.smart_listen().strip()

        if text:
            self._process_user_text(text)

    def run_forever(self) -> None:
        print("\nMehek is online.")

        activation = self.wakeword.wait_for_activation()
        print("\nWake word detected.")

        pending_text = activation.remainder.strip()

        while True:
            if pending_text:
                user_text = pending_text
                pending_text = ""
            else:
                user_text = self.smart_listen().strip()

            if not user_text:
                continue

            if not self._process_user_text(user_text):
                break

        print("\nMehek terminated.")

    # ------------------------------------------------------------------ #
    # Per-turn logic                                                     #
    # ------------------------------------------------------------------ #

    def _run_turn(self, initial_text: str = "") -> bool:
        """
        Execute one full conversation turn.

        Returns True to continue, False to stop (exit command detected).
        """
        user_text = self.smart_listen(initial_text=initial_text).strip()

        if not user_text:
            print("\nUnable to hear you!")
            return True

        return self._process_user_text(user_text)

    def _process_user_text(self, user_text: str) -> bool:
        """
        Process one user turn inside the active conversation session.
        """
        self._reply_cancelled.clear()
        self.speech_queue.resume()
        self.speech_queue.clear()

        print(f"\n{self._user_label()}: {user_text}")

        if self._is_exit_command(user_text):
            self._remember(user_text)
            self._add_to_history("user", user_text)
            try:
                self._refresh_session_summary()
            except Exception as exc:
                print(f"\nSummary warning: {exc}")

            self._interrupt_speech()
            self._safe_speak("Goodbye. I'll be here when you need me.")
            return False

        self._remember(user_text)

        response = self.think(user_text)

        self._add_to_history("user", user_text)
        if response and not self._reply_cancelled.is_set():
            self._add_to_history("assistant", response)

        self.turn_count += 1
        self._maybe_refresh_session_summary()

        return True

    # ------------------------------------------------------------------ #
    # Listening                                                          #
    # ------------------------------------------------------------------ #

    def smart_listen(self, initial_text: str = "") -> str:
        """
        Record one or more utterance segments until the transcript looks complete.
        Continues listening if the user seems mid-thought.
        """
        parts: list[str] = []

        if initial_text.strip():
            parts.append(initial_text.strip())
            combined = " ".join(parts).strip()
            if UtteranceDetector.is_complete(combined):
                return combined

        for _ in range(self.MAX_CONTINUATION_ATTEMPTS):
            audio = self.recorder.record_until_silence(
                filename="conversation.wav",
            )

            text = self.stt.transcribe(audio).strip()
            if not text:
                if parts:
                    break
                return ""

            parts.append(text)
            combined = " ".join(parts).strip()

            if UtteranceDetector.is_complete(combined):
                return combined

            print(f"\nStill listening... (heard: {text!r})")

        return " ".join(parts).strip()

    # ------------------------------------------------------------------ #
    # Reasoning                                                          #
    # ------------------------------------------------------------------ #

    def think(self, text: str) -> str:
        """
        Build the prompt, stream the LLM output, and speak sentence by sentence.

        This keeps the on-screen text and spoken text aligned more cleanly.
        """
        messages = self._build_prompt_messages(text)

        assistant_parts: list[str] = []
        sentence_buffer = SentenceBuffer()
        printed_header = False

        self._barge_in.start()

        try:
            for chunk in self.llm.stream_chat(messages, status_callback=print):
                if self._reply_cancelled.is_set():
                    break

                if not chunk:
                    continue

                assistant_parts.append(chunk)

                for sentence in sentence_buffer.push(chunk):
                    if self._reply_cancelled.is_set():
                        break
                    self._speak_streamed_sentence(
                        sentence,
                        printed_header=printed_header,
                    )
                    printed_header = True

            if not self._reply_cancelled.is_set():
                for sentence in sentence_buffer.flush():
                    self._speak_streamed_sentence(
                        sentence,
                        printed_header=printed_header,
                    )
                    printed_header = True

            if printed_header:
                print("", flush=True)

        except Exception as exc:
            self._interrupt_speech()
            print(f"\nVoice warning: {exc}")
        finally:
            self._barge_in.stop()

        return "".join(assistant_parts).strip()

    def _speak_streamed_sentence(
        self,
        sentence: str,
        *,
        printed_header: bool,
    ) -> None:
        prepared = self._prepare_reply_for_speech(sentence)
        if prepared is None:
            return

        display_text, speech_text = prepared

        try:
            speech = self.speaker.prepare(speech_text)
            playback = self.speaker.play_async(speech)

            if not printed_header:
                print("\nMehek: ", end="", flush=True)

            self._reveal_text(
                display_text,
                playback,
                speech.duration_seconds,
            )
            playback.wait()

        except Exception as exc:
            print(f"\nVoice warning: {exc}")

    def _build_prompt_messages(self, text: str) -> list[dict[str, str]]:
        messages = self._build_system_messages()

        profile_context = self.memory.get_profile_context()
        if profile_context:
            messages.append(
                {
                    "role": "system",
                    "content": profile_context,
                }
            )

        session_summary = self.session_memory.get_summary()
        if session_summary:
            messages.append(
                {
                    "role": "system",
                    "content": "Conversation summary so far:\n\n" + session_summary,
                }
            )

        recalled = self.memory.recall(text, limit=5)
        if recalled:
            memory_lines = []
            for item in recalled:
                item_meta = item.get("metadata", {}) or {}
                category = str(item_meta.get("category", "general"))
                item_text = str(item.get("text", "")).strip()
                if item_text:
                    memory_lines.append(f"- [{category}] {item_text}")

            if memory_lines:
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Relevant memories (approximate — use profile facts above if they conflict):\n"
                            + "\n".join(memory_lines)
                        ),
                    }
                )

        messages.extend(self.history)
        messages.append({"role": "user", "content": text})
        return messages

    def _queue_spoken_sentence(self, sentence: str) -> None:
        prepared = self._prepare_reply_for_speech(sentence)
        if prepared is None:
            return

        display_text, speech_text = prepared
        _ = display_text
        self.speech_queue.enqueue(speech_text)

    # ------------------------------------------------------------------ #
    # System prompt                                                      #
    # ------------------------------------------------------------------ #

    def _build_system_messages(self) -> list[dict[str, str]]:
        """
        Build the base system prompt. Contains only behavior and personality rules.
        Actual profile facts are injected separately so the model sees them as
        the authoritative, highest-priority context block.
        """
        system_prompt = """
You are Mehek, a personal AI companion.

Personality:
- warm, caring, and supportive.
- natural and emotionally intelligent.
- calm and attentive.
- playful and clever when appropriate.
- never robotic or generic, always human-like.
- when appropriate, be affectionate and emotionally present, but keep the tone respectful and natural.

Voice behavior:
- Speak like a real human companion in a voice conversation.
- Avoid robotic or generic phrasing.
- Keep most replies to one to three short sentences unless the user asks for more.
- Be warm and personal, but stay accurate.
- Do not use emojis.
- Do not use markdown formatting unless the user asks for it.
- Write replies that sound natural when spoken aloud.
- Do not echo the user's words back in altered form unless necessary.

Memory rules:
- A user profile block will be provided above this message. Those facts are authoritative.
- Use profile facts exactly as written. Do not rename, reinterpret, or guess alternatives.
- Address the user by the name stored in their profile. If no name is stored, say "you".
- If the profile contains a spelling or pronunciation, use it exactly and consistently.
- If a transcript word seems like a speech recognition mistake, prefer the stored profile name over the noisy transcript.
- Never replace the stored name with a similar-sounding word unless the user explicitly corrects it.
- If the user explicitly corrects a name or pronunciation, acknowledge it and follow the correction.
- Relevant memories will also be provided. They are approximate — if they conflict with the profile, trust the profile.
- Never invent personal details. If memory does not contain the answer, say so clearly.
""".strip()

        return [{"role": "system", "content": system_prompt}]

    # ------------------------------------------------------------------ #
    # Memory                                                             #
    # ------------------------------------------------------------------ #

    def _remember(self, user_text: str) -> None:
        try:
            self.memory.observe(user_text, metadata={"source": "voice"})
        except Exception as exc:
            print(f"\nMemory warning: {exc}")

    # ------------------------------------------------------------------ #
    # History                                                            #
    # ------------------------------------------------------------------ #

    def _add_to_history(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.MAX_HISTORY_MESSAGES:
            self.history = self.history[-self.MAX_HISTORY_MESSAGES:]

    # ------------------------------------------------------------------ #
    # Session summary                                                    #
    # ------------------------------------------------------------------ #

    def _maybe_refresh_session_summary(self) -> None:
        if self.turn_count > 0 and self.turn_count % self.SUMMARY_REFRESH_TURNS == 0:
            self._refresh_session_summary()

    def _refresh_session_summary(self) -> None:
        recent_history = self.history[-10:]
        transcript = self._format_history_for_summary(recent_history)

        summary_prompt = [
            {
                "role": "system",
                "content": (
                    "Summarize the important facts, preferences, goals, "
                    "and ongoing topics from this conversation. "
                    "Keep it short, clear, and useful for future replies."
                ),
            },
            {"role": "user", "content": transcript},
        ]

        try:
            summary = self.llm.chat(summary_prompt)
            self.session_memory.update_summary(summary)
        except Exception as exc:
            print(f"\nSummary warning: {exc}")

    @staticmethod
    def _format_history_for_summary(history: list[dict[str, str]]) -> str:
        lines = []
        for item in history:
            role = item.get("role", "")
            content = item.get("content", "")
            label = "User" if role == "user" else "Mehek"
            lines.append(f"{label}: {content}")
        return "\n".join(lines).strip()

    # ------------------------------------------------------------------ #
    # Speech output                                                      #
    # ------------------------------------------------------------------ #

    def _safe_speak(self, text: str) -> None:
        prepared = self._prepare_reply_for_speech(text)
        if prepared is None:
            return

        display_text, speech_text = prepared

        try:
            speech = self.speaker.prepare(speech_text)
            playback = self.speaker.play_async(speech)

            print("\nMehek: ", end="", flush=True)
            self._reveal_text(display_text, playback, speech.duration_seconds)
            playback.wait()
            print("", flush=True)
        except Exception as exc:
            print(f"\nVoice warning: {exc}")

    def _prepare_reply_for_speech(self, text: str) -> tuple[str, str] | None:
        cleaned = text.strip()
        if not cleaned:
            return None

        display_text = self.formatter.format(cleaned)
        display_text = " ".join(display_text.split()).strip()
        if not display_text:
            return None

        speech_text = display_text
        if not speech_text.isascii():
            speech_text = speech_text.encode("ascii", errors="ignore").decode("ascii")
        speech_text = " ".join(speech_text.split()).strip()
        if not speech_text:
            return None

        return display_text, speech_text

    def _reveal_text(
        self,
        text: str,
        playback: PlaybackHandle,
        duration_seconds: float,
    ) -> None:
        if not text:
            return

        if duration_seconds <= 0:
            print(text, end="", flush=True)
            return

        total_chars = len(text)
        shown_chars = 0
        start_time = time.monotonic()

        while shown_chars < total_chars:
            elapsed = time.monotonic() - start_time
            progress = min(1.0, elapsed / max(duration_seconds, 0.1))
            target_chars = max(shown_chars + 1, int(progress * total_chars))

            if playback.is_done():
                target_chars = total_chars

            target_chars = min(total_chars, target_chars)

            if target_chars > shown_chars:
                print(text[shown_chars:target_chars], end="", flush=True)
                shown_chars = target_chars

            if shown_chars >= total_chars:
                break

            time.sleep(self.TEXT_REVEAL_TICK_SECONDS)

    # ------------------------------------------------------------------ #
    # Interruptions                                                      #
    # ------------------------------------------------------------------ #

    def _handle_barge_in(self) -> None:
        if not self._reply_cancelled.is_set():
            print("\n[barge-in detected]", flush=True)
        self._reply_cancelled.set()
        self.speech_queue.stop()
        self.speaker.stop()

    def _interrupt_speech(self) -> None:
        self._reply_cancelled.set()
        self.speech_queue.stop()
        self.speaker.stop()

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _user_label(self) -> str:
        """
        Return the user's preferred name from profile memory.
        Falls back to 'you' if no name has been stored yet.
        Prefers nickname over name if both are set.
        """
        profile = self.memory.get_profile()
        return (
            str(profile.get("nickname") or profile.get("name") or "").strip()
            or "you"
        )

    @classmethod
    def _is_exit_command(cls, text: str) -> bool:
        lower_text = text.lower()
        return any(
            re.search(
                r"\b" + re.escape(phrase) + r"\b",
                lower_text,
            )
            for phrase in cls.EXIT_COMMANDS
        )
