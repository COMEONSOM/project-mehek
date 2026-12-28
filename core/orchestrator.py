from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Callable, Dict, List, Optional

from configs.settings import settings
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_provider import GroqError, GroqProvider
from services.ai.llm import (
    GeminiConfigError,
    GeminiConnectionError,
    GeminiError,
    LLMClient,
    get_default_client,
)
from services.ai.provider import AIProviderManager, GeminiProvider, OllamaError, ProviderStatusCallback
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus, build_default_registry
from services.automation.fast_commands import FastCommandMatcher
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.memory.memory_manager import MemoryManager
from services.memory.session_memory import SessionMemory
from services.nlu.engine import CommandUnderstandingEngine, StructuredIntent
from services.voice.speech_formatter import SpeechFormatter

logger = logging.getLogger(__name__)

ConfirmCallback = Callable[[str, dict], bool]


@dataclass
class PendingAction:
    """Stateful deterministic action awaiting user selection (e.g. Chrome profile, wallpaper)."""

    action_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    pending_selection: str = "chrome_profile"
    available_profiles: List[Dict[str, Any]] = field(default_factory=list)
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    selected_candidate: Optional[Dict[str, Any]] = None
    created_at: float = 0.0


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
        "i will see you soon",
        "i will see you later",
        "i will talk to you later",
        "talk to you later",
    )

    MAX_HISTORY_MESSAGES = 20
    SUMMARY_REFRESH_TURNS = 10
    TEXT_REVEAL_TICK_SECONDS = 0.03
    MAX_CONTINUATION_ATTEMPTS = 4
    MAX_TOOL_CALLS_PER_TURN = 3
    PENDING_ACTION_TIMEOUT_SECONDS = 120.0

    def __init__(
        self,
        *,
        voice_enabled: Optional[bool] = None,
        llm: Optional[LLMClient] = None,
        groq: Optional[GroqProvider] = None,
        provider_manager: Optional[AIProviderManager] = None,
        budget: Optional[UsageBudgetTracker] = None,
        on_provider_status: ProviderStatusCallback = None,
        registry: Optional[CommandRegistry] = None,
        fast_matcher: Optional[FastCommandMatcher] = None,
        nlu: Optional[CommandUnderstandingEngine] = None,
        memory: Optional[MemoryManager] = None,
        session_memory: Optional[SessionMemory] = None,
        capture: Optional[BehaviouralCaptureEngine] = None,
        analytics: Optional[BehaviouralAnalytics] = None,
        personalization: Optional[PersonalizationEngine] = None,
        experience_memory: Optional[Any] = None,
    ) -> None:
        settings.ensure_dirs()

        self.session_id = uuid.uuid4().hex[:12]
        self.llm = llm or get_default_client()
        self.groq = groq or GroqProvider()
        self.budget = budget or UsageBudgetTracker()
        self.on_provider_status = on_provider_status
        self.provider_manager = provider_manager or AIProviderManager(
            groq=self.groq,
            primary=GeminiProvider(self.llm),
            budget=self.budget,
        )
        self.registry = registry or build_default_registry()
        self.memory = memory or MemoryManager()
        self.session_memory = session_memory or SessionMemory()

        self.capture = capture or BehaviouralCaptureEngine()
        self.analytics = analytics or BehaviouralAnalytics(self.capture)
        self.personalization = personalization or PersonalizationEngine(
            capture=self.capture,
            analytics=self.analytics,
        )
        from services.oblique.experience_memory import ObliqueExperienceMemory
        from services.oblique.memory_qa import ObliqueMemoryController

        self.experience_memory = experience_memory or ObliqueExperienceMemory(
            db_path=self.capture.db_path
        )
        self.memory_controller = ObliqueMemoryController(
            memory=self.memory,
            experience_memory=self.experience_memory,
        )
        self.fast_matcher = fast_matcher or FastCommandMatcher(
            custom_aliases=self.personalization.get_aliases(),
            custom_workflows=self.personalization.get_workflows(),
        )
        self.nlu = nlu or CommandUnderstandingEngine()

        self.formatter = SpeechFormatter()
        self._reply_cancelled = Event()
        self.history: list[dict[str, str]] = []
        self.session_actions: list[str] = []
        self.turn_count = 0
        self._pending_action: Optional[PendingAction] = None
        self.pending_action_timeout_seconds = self.PENDING_ACTION_TIMEOUT_SECONDS
        self.session_selected_profile: Optional[str] = None

        self.voice_enabled = settings.voice_mode if voice_enabled is None else voice_enabled
        self.recorder = None
        self.stt = None
        self.tts = None
        self.speaker = None
        self.speech_queue = None
        self.wakeword = None
        self._barge_in = None

        if self.voice_enabled:
            self._init_voice_pipeline()

    def _init_voice_pipeline(self) -> None:
        try:
            from services.voice.barge_in import BargeInMonitor
            from services.voice.microphone import MicrophoneRecorder
            from services.voice.speaker import Speaker
            from services.voice.speech_queue import SpeechQueue
            from services.voice.speech_to_text import SpeechToText
            from services.voice.text_to_speech import PiperTTS
            from services.voice.wakeword import WakeWordDetector

            self.recorder = MicrophoneRecorder()
            self.stt = SpeechToText()
            self.tts = PiperTTS()
            self.speaker = Speaker(self.tts)
            self.speech_queue = SpeechQueue(self.speaker)
            self.wakeword = WakeWordDetector(self.recorder, self.stt)
            self._barge_in = BargeInMonitor(on_interrupt=self._handle_barge_in)
        except Exception as exc:
            logger.warning("Voice pipeline unavailable (%s). Falling back to text mode.", exc)
            self.voice_enabled = False

    # ------------------------------------------------------------------ #
    # Public entry points                                                #
    # ------------------------------------------------------------------ #

    def run_once(self) -> None:
        if not self.voice_enabled or not self.wakeword:
            user_text = input(f"\n{self._user_label()}: ").strip()
            if user_text:
                self._process_user_text(user_text, speak=False)
            return

        activation = self.wakeword.wait_for_activation()
        text = activation.remainder.strip()
        if not text:
            text = self.smart_listen().strip()

        if text:
            self._process_user_text(text, speak=True)

    def run_forever(self) -> None:
        if not self.voice_enabled or not self.wakeword:
            self.run_text_loop()
            return

        print("\nMehek is online (Voice Mode).")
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

            if not self._process_user_text(user_text, speak=True):
                break

        print("\nMehek terminated.")

    def run_text_loop(self) -> None:
        """Interactive terminal text loop (no microphone required)."""
        print("\nMehek is online (Terminal Mode). Type 'exit' to quit, or '/help' for commands.")
        while True:
            try:
                user_text = input(f"\n{self._user_label()}: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nMehek terminated.")
                break

            if not user_text:
                continue

            if user_text.startswith("/"):
                self._handle_cli_command(user_text)
                continue

            if not self._process_user_text(user_text, speak=False):
                break

        print("\nMehek terminated.")

    # ------------------------------------------------------------------ #
    # Per-turn logic                                                     #
    # ------------------------------------------------------------------ #

    def _process_user_text(
        self,
        user_text: str,
        *,
        speak: bool = True,
        confirm_callback: Optional[ConfirmCallback] = None,
    ) -> bool:
        self._reply_cancelled.clear()
        if self.speech_queue:
            self.speech_queue.resume()
            self.speech_queue.clear()

        if speak:
            print(f"\n{self._user_label()}: {user_text}")

        if self._is_exit_command(user_text):
            self._remember(user_text)
            self._add_to_history("user", user_text)
            if len(self.session_actions) >= 2:
                self.capture.record_workflow(session_id=self.session_id, actions=self.session_actions)
            try:
                self._refresh_session_summary()
            except Exception as exc:
                logger.warning("Summary warning: %s", exc)

            if speak and self.speaker:
                self._interrupt_speech()
                self._safe_speak("Goodbye. I'll be here when you need me.")
            else:
                print("\nMehek: Goodbye. I'll be here when you need me.")
            return False

        self._remember(user_text)
        response = self.think(user_text, speak=speak, confirm_callback=confirm_callback)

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
        if not self.recorder or not self.stt:
            return initial_text.strip()

        from services.voice.utterance_detector import UtteranceDetector

        parts: list[str] = []
        if initial_text.strip():
            parts.append(initial_text.strip())
            combined = " ".join(parts).strip()
            if UtteranceDetector.is_complete(combined):
                return combined

        for _ in range(self.MAX_CONTINUATION_ATTEMPTS):
            audio = self.recorder.record_until_silence(filename="conversation.wav")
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
    # Gemini Cloud Reasoning & Direct Action Execution                   #
    # ------------------------------------------------------------------ #

    def _emit_provider_status(
        self,
        callback: ProviderStatusCallback,
        provider: str,
        state: str,
        message: str,
    ) -> None:
        cb = callback or self.on_provider_status
        if cb:
            cb(provider, state, message)

    def think(
        self,
        text: str,
        *,
        speak: bool = True,
        confirm_callback: Optional[ConfirmCallback] = None,
        provider_status_callback: ProviderStatusCallback = None,
    ) -> str:
        """
        Execute strictly in priority order:
        1. Oblique AI (deterministic + fuzzy + contextual)
        2. Groq Cloud API
        3. Google Gemini Cloud API
        """
        turn_start = time.perf_counter()
        self._emit_provider_status(
            provider_status_callback,
            "oblique_ai",
            "running",
            "Oblique AI is running",
        )

        # Level 1a: Persistent Memory Observation & Correction Handling (Text + Voice)
        obs = self.memory_controller.observe_and_learn(
            text,
            source="voice" if self.voice_enabled else "text",
        )
        for mem_evt in obs.events:
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "memory",
                mem_evt,
            )
        if obs.direct_reply:
            self._deliver_reply(obs.direct_reply, speak=speak)
            self._record_turn(
                text,
                status="success",
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                execution_source="oblique_memory",
            )
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "completed",
                "Oblique AI updated persistent memory.",
            )
            return obs.direct_reply

        # Level 1b: Local-First Persistent Memory Retrieval (Identity/Profile QA)
        mem_answer = self.memory_controller.try_answer_locally(text)
        if mem_answer is not None:
            reply_txt, mem_evt = mem_answer
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "memory",
                mem_evt,
            )
            self._deliver_reply(reply_txt, speak=speak)
            self._record_turn(
                text,
                status="success",
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                execution_source="oblique_memory",
            )
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "completed",
                "Oblique AI answered from persistent memory.",
            )
            return reply_txt

        # Check stateful pending deterministic selection (e.g. Chrome profile) first
        if self._pending_action is not None:
            if (time.monotonic() - self._pending_action.created_at) > self.pending_action_timeout_seconds:
                self._pending_action = None
            elif self._pending_action.pending_selection == "chrome_profile":
                handled, reply = self._try_handle_pending_chrome_profile(
                    user_text=text,
                    turn_start=turn_start,
                    speak=speak,
                    confirm_callback=confirm_callback,
                )
                if handled:
                    self._emit_provider_status(
                        provider_status_callback,
                        "oblique_ai",
                        "completed",
                        "Oblique AI completed the request.",
                    )
                    return reply
            elif self._pending_action.pending_selection in {
                "wallpaper_choice",
                "wallpaper_confirm",
                "settings_followup",
            }:
                handled, reply = self._try_handle_pending_env_action(
                    user_text=text,
                    turn_start=turn_start,
                    speak=speak,
                )
                if handled:
                    self._emit_provider_status(
                        provider_status_callback,
                        "oblique_ai",
                        "completed",
                        "Oblique AI completed the request.",
                    )
                    return reply

        fast_match = self.fast_matcher.match(text)
        if fast_match is not None:
            self._update_nlu_context_from_fast_match(fast_match.action_name, fast_match.arguments)
            reply = self._execute_fast_path(
                user_text=text,
                action_name=fast_match.action_name,
                arguments=fast_match.arguments,
                workflow_steps=fast_match.workflow_steps,
                turn_start=turn_start,
                speak=speak,
                confirm_callback=confirm_callback,
            )
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "completed",
                "Oblique AI completed the request.",
            )
            return reply

        # Level 1b: Oblique AI Fuzzy / Contextual / Conversational Engine
        nlu_res = self.nlu.parse(text, user_name=self._user_label())
        if nlu_res.decision == "reply":
            if nlu_res.clears_pending:
                self._pending_action = None
            self._deliver_reply(nlu_res.reply_message, speak=speak)
            self._record_turn(
                text,
                status="success",
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                execution_source="oblique_ai",
            )
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "completed",
                "Oblique AI completed the request.",
            )
            return nlu_res.reply_message
        if nlu_res.decision == "clarify":
            self._deliver_reply(nlu_res.clarification_message, speak=speak)
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "completed",
                "Oblique AI completed the request.",
            )
            return nlu_res.clarification_message
        if nlu_res.decision == "execute" and nlu_res.intent is not None:
            if nlu_res.intent.action in {"wallpaper_discover", "wallpaper_pick_manual"}:
                reply = self._handle_wallpaper_workflow(
                    action=nlu_res.intent.action,
                    user_text=text,
                    turn_start=turn_start,
                    speak=speak,
                )
                self._emit_provider_status(
                    provider_status_callback,
                    "oblique_ai",
                    "completed",
                    "Oblique AI handled wallpaper discovery.",
                )
                return reply

            if nlu_res.intent.action == "open_settings_page":
                res = self.registry.execute("open_settings_page", {"target": nlu_res.intent.target})
                reply = res.message
                if res.status == CommandStatus.SUCCESS and res.data.get("destination_key") in {"bluetooth", "wifi_network"}:
                    self._pending_action = PendingAction(
                        action_name="open_settings_page",
                        arguments={"target": res.data.get("destination_key")},
                        pending_selection="settings_followup",
                        created_at=time.monotonic(),
                    )
                self._deliver_reply(reply, speak=speak)
                self._record_turn(
                    text,
                    status="success" if res.status == CommandStatus.SUCCESS else "failed",
                    response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                    execution_source="oblique_ai",
                )
                self._emit_provider_status(
                    provider_status_callback,
                    "oblique_ai",
                    "completed",
                    "Oblique AI opened Windows Settings.",
                )
                return reply

            if nlu_res.intent.action == "adjust_brightness":
                res = self.registry.execute("adjust_brightness", dict(nlu_res.intent.parameters))
                if res.status == CommandStatus.FAILED and not res.data.get("supported", True):
                    nav = self.registry.execute("open_settings_page", {"target": "display"})
                    reply = f"{res.message} {nav.message}".strip()
                else:
                    reply = res.message
                self._deliver_reply(reply, speak=speak)
                self._record_turn(
                    text,
                    status="success" if res.status == CommandStatus.SUCCESS else "failed",
                    response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                    execution_source="oblique_ai",
                )
                self._emit_provider_status(
                    provider_status_callback,
                    "oblique_ai",
                    "completed",
                    "Oblique AI handled brightness control.",
                )
                return reply

            if nlu_res.intent.action in {"inspect_last_launch", "recover_failed_launch"}:
                reply = self._handle_launch_inspection_or_recovery(
                    action=nlu_res.intent.action,
                    user_text=text,
                    turn_start=turn_start,
                    speak=speak,
                )
                self._emit_provider_status(
                    provider_status_callback,
                    "oblique_ai",
                    "completed",
                    "Oblique AI completed the request.",
                )
                return reply

            mapped_action, mapped_args = self._intent_to_command(nlu_res.intent)
            if mapped_action and self.registry.has(mapped_action):
                self.nlu.context_manager.update(
                    action=nlu_res.intent.action,
                    target=nlu_res.intent.target,
                    target_category=nlu_res.intent.target_category,
                    browser=nlu_res.intent.browser,
                    search_provider=nlu_res.intent.search_provider,
                    profile=nlu_res.intent.profile,
                    folder=nlu_res.intent.folder,
                    parameters=mapped_args,
                )
                reply = self._execute_fast_path(
                    user_text=text,
                    action_name=mapped_action,
                    arguments=mapped_args,
                    turn_start=turn_start,
                    speak=speak,
                    confirm_callback=confirm_callback,
                    matched_entity=nlu_res.matched_entity,
                    matched_alias=nlu_res.matched_alias,
                    similarity_score=nlu_res.confidence,
                    context_used=nlu_res.context_used,
                )
                self._emit_provider_status(
                    provider_status_callback,
                    "oblique_ai",
                    "completed",
                    "Oblique AI completed the request.",
                )
                return reply

        # Level 1c: Oblique AI Experience Memory (distilled / verified local reuse)
        exp = self.experience_memory.retrieve_similar_experience(text)
        if exp is not None and self.registry.has(exp.tool_name):
            self.experience_memory.mark_reused(exp.episode_id)
            reply = self._execute_fast_path(
                user_text=text,
                action_name=exp.tool_name,
                arguments=exp.tool_args,
                turn_start=turn_start,
                speak=speak,
                confirm_callback=confirm_callback,
                similarity_score=exp.score,
                context_used=True,
            )
            self._emit_provider_status(
                provider_status_callback,
                "oblique_ai",
                "completed",
                "Oblique AI completed the request using learned experience.",
            )
            return reply

        messages = self._build_prompt_messages(text)
        tools = self.registry.get_gemini_tools()

        cb = provider_status_callback or self.on_provider_status
        provider_res = self.provider_manager.generate_with_tools(
            messages,
            tools=tools,
            status_callback=cb,
        )
        if provider_res.provider_used == "none":
            reply = provider_res.user_error or (
                "Cloud AI services are temporarily unavailable. "
                "Please try again later. Your command was not executed."
            )
            self._deliver_reply(reply, speak=speak)
            self._record_turn(
                text,
                status="failed",
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                error=reply,
                execution_source="none",
                fallback_used=provider_res.fallback_used,
            )
            return reply

        turn_result = provider_res.turn
        exec_source = provider_res.provider_used  # "groq" | "gemini" | "ollama"
        completed_label = (
            f"Ollama / {turn_result.model or settings.ollama_model or 'qwen'}"
            if exec_source == "ollama"
            else exec_source.capitalize()
        )

        if turn_result.function_calls:
            reply = self._handle_function_calls(
                user_text=text,
                messages=messages,
                calls=turn_result.function_calls[: self.MAX_TOOL_CALLS_PER_TURN],
                model_content=turn_result.model_content,
                turn_start=turn_start,
                speak=speak,
                confirm_callback=confirm_callback,
                execution_source=exec_source,
                fallback_used=provider_res.fallback_used,
            )
            self._emit_provider_status(
                provider_status_callback,
                exec_source,
                "completed",
                f"{completed_label} — Local inference completed." if exec_source == "ollama" else f"{completed_label} completed the request.",
            )
            return reply

        reply = turn_result.text or "I'm here. Could you rephrase that?"
        total_ms = (time.perf_counter() - turn_start) * 1000.0
        self._deliver_reply(reply, speak=speak)
        self._record_turn(
            text,
            status="success",
            response_time_ms=total_ms,
            execution_source=exec_source,
            fallback_used=provider_res.fallback_used,
        )
        self._emit_provider_status(
            provider_status_callback,
            exec_source,
            "completed",
            f"{completed_label} — Local inference completed." if exec_source == "ollama" else f"{completed_label} completed the request.",
        )
        return reply

    def _execute_fast_path(
        self,
        *,
        user_text: str,
        action_name: str,
        arguments: dict,
        workflow_steps: Optional[list] = None,
        turn_start: float,
        speak: bool,
        confirm_callback: Optional[ConfirmCallback],
        matched_entity: str = "",
        matched_alias: str = "",
        similarity_score: float = 1.0,
        context_used: bool = False,
    ) -> str:
        exec_start = time.perf_counter()
        if action_name == "custom_workflow" and workflow_steps:
            messages_out: list[str] = []
            overall_ok = True
            for step in workflow_steps:
                s_name = str(step.get("action", "")).strip()
                s_args = step.get("arguments", {}) if isinstance(step.get("arguments"), dict) else {}
                res = self.registry.execute(s_name, s_args)
                if res.status == CommandStatus.PENDING_CONFIRMATION:
                    if self._ask_confirmation(s_name, s_args, confirm_callback):
                        res = self.registry.execute(s_name, s_args, confirmed=True)
                    else:
                        res = CommandResult(status=CommandStatus.SKIPPED, message=f"Cancelled '{s_name}'.", data={})
                if res.status != CommandStatus.SUCCESS:
                    overall_ok = False
                messages_out.append(res.message)
                self.session_actions.append(s_name)

            exec_ms = (time.perf_counter() - exec_start) * 1000.0
            total_ms = (time.perf_counter() - turn_start) * 1000.0
            self.capture.record_interaction(
                session_id=self.session_id,
                user_command=user_text,
                normalized_intent=str(arguments.get("trigger", "custom_workflow")),
                action_name="custom_workflow",
                action_params=arguments,
                status="success" if overall_ok else "failed",
                first_attempt_success=overall_ok,
                response_time_ms=total_ms,
                execution_time_ms=exec_ms,
                execution_source="deterministic_fast_path",
            )
            reply = " ".join(m for m in messages_out if m).strip()
            self._deliver_reply(reply, speak=speak)
            return reply

        # Reuse session-selected Chrome profile for browser actions when not overridden
        if (
            action_name in {"open_website", "search_google", "search_youtube", "search_web", "open_chrome"}
            and not arguments.get("profile_name")
            and (arguments.get("browser") in {None, "chrome"})
            and self.session_selected_profile
        ):
            arguments = dict(arguments)
            arguments["profile_name"] = self.session_selected_profile

        cmd_result = self.registry.execute(action_name, arguments)

        if cmd_result.status == CommandStatus.PENDING_CONFIRMATION:
            approved = self._ask_confirmation(action_name, arguments, confirm_callback)
            if approved:
                cmd_result = self.registry.execute(action_name, arguments, confirmed=True)
            else:
                cmd_result = CommandResult(
                    status=CommandStatus.SKIPPED,
                    message=f"Cancelled '{action_name}' as requested.",
                    data={"command": action_name, "arguments": arguments},
                )

        exec_ms = (time.perf_counter() - exec_start) * 1000.0
        total_ms = (time.perf_counter() - turn_start) * 1000.0
        self.session_actions.append(action_name)

        if cmd_result.data.get("needs_selection"):
            self._pending_action = PendingAction(
                action_name=action_name,
                arguments=dict(arguments),
                pending_selection="chrome_profile",
                available_profiles=list(cmd_result.data.get("available_profiles", [])),
                created_at=time.monotonic(),
            )
            self.capture.record_interaction(
                session_id=self.session_id,
                user_command=user_text,
                normalized_intent=action_name,
                action_name=action_name,
                action_params=arguments,
                status="pending_selection",
                first_attempt_success=False,
                response_time_ms=total_ms,
                execution_time_ms=exec_ms,
                execution_source="deterministic_fast_path",
            )
            reply = cmd_result.message
            self._deliver_reply(reply, speak=speak)
            return reply

        self._pending_action = None
        if (
            cmd_result.status == CommandStatus.SUCCESS
            and action_name in {"open_website", "search_google", "search_youtube", "search_web", "open_chrome"}
            and arguments.get("profile_name")
        ):
            self.session_selected_profile = str(arguments["profile_name"])
        self.capture.record_interaction(
            session_id=self.session_id,
            user_command=user_text,
            normalized_intent=action_name,
            action_name=action_name,
            action_params=arguments,
            status=cmd_result.status.value,
            first_attempt_success=(cmd_result.status == CommandStatus.SUCCESS),
            response_time_ms=total_ms,
            execution_time_ms=exec_ms,
            error_message="" if cmd_result.status == CommandStatus.SUCCESS else cmd_result.message,
            execution_source="oblique_ai",
            matched_entity=matched_entity,
            matched_alias=matched_alias,
            similarity_score=similarity_score,
            context_used=context_used,
        )

        reply = cmd_result.message
        self._deliver_reply(reply, speak=speak)
        return reply

    def _update_nlu_context_from_fast_match(self, action_name: str, arguments: Dict[str, Any]) -> None:
        if action_name == "open_website":
            raw_target = str(arguments.get("url", ""))
            canonical = raw_target
            for ent in self.nlu.registry.list_entities():
                if ent.official_url and ent.official_url.rstrip("/") == raw_target.rstrip("/"):
                    canonical = ent.entity_id
                    break
            self.nlu.context_manager.update(
                action="open",
                target=canonical,
                target_category="website",
                browser=arguments.get("browser"),
                profile=arguments.get("profile_name"),
            )
        elif action_name in {"search_google", "search_youtube", "search_web"}:
            provider = (
                "google"
                if action_name == "search_google"
                else ("youtube" if action_name == "search_youtube" else str(arguments.get("search_provider", "google")))
            )
            self.nlu.context_manager.update(
                action="search",
                target=str(arguments.get("query", "")),
                target_category="query",
                browser=arguments.get("browser"),
                search_provider=provider,
                profile=arguments.get("profile_name"),
            )
        elif action_name in {"search_pdfs", "search_documents"}:
            self.nlu.context_manager.update(
                action=action_name,
                target=str(arguments.get("query", "")),
                target_category="pdf" if action_name == "search_pdfs" else "document",
                folder=arguments.get("folder"),
                parameters=arguments,
            )

    def _handle_launch_inspection_or_recovery(
        self,
        *,
        action: str,
        user_text: str,
        turn_start: float,
        speak: bool,
    ) -> str:
        from services.automation.execution_verifier import (
            find_windows,
            get_execution_ledger,
            is_pid_running,
        )

        ledger = get_execution_ledger()
        last = ledger.last_launch
        if last is None:
            reply = "I haven't launched an application in this session yet."
            self._deliver_reply(reply, speak=speak)
            self._record_turn(
                user_text,
                status="success",
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                execution_source="oblique_ai",
            )
            return reply

        running = is_pid_running(last.pid) if last.pid else False
        wins = find_windows(pid=last.pid, title_hint=last.app_name)
        win_title = wins[0].title if wins else last.window_title

        if action == "inspect_last_launch":
            if running or wins:
                details = [f"I launched {last.app_name} from `{last.target}`"]
                if last.pid:
                    details.append(f"PID {last.pid}")
                if win_title:
                    details.append(f"window '{win_title}' (visible={bool(wins)})")
                reply = ", ".join(details) + "."
            else:
                reply = (
                    f"I attempted to launch {last.app_name} (`{last.target}`), "
                    "but no active process or visible window is currently detected."
                )
            self._deliver_reply(reply, speak=speak)
            self._record_turn(
                user_text,
                status="success",
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                execution_source="oblique_ai",
            )
            return reply

        # action == "recover_failed_launch"
        self.experience_memory.record_failure(
            raw_command=user_text,
            tool_name=last.action_name,
            error_message=f"User reported {last.app_name} did not open (running={running}, visible={bool(wins)}).",
            recovery_action=f"relaunch:{last.app_name}",
            resolved=False,
        )
        res = self.registry.execute("launch_application", {"app_name": last.app_name})
        if res.status == CommandStatus.SUCCESS:
            reply = f"Re-attempted launching {last.app_name}: {res.message}"
        else:
            reply = f"Diagnosis: {last.app_name} (`{last.target}`) could not be opened. {res.message}"
        self._deliver_reply(reply, speak=speak)
        self._record_turn(
            user_text,
            status="success" if res.status == CommandStatus.SUCCESS else "failed",
            response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
            execution_source="oblique_ai",
        )
        return reply

    def _handle_wallpaper_workflow(
        self,
        *,
        action: str,
        user_text: str,
        turn_start: float,
        speak: bool,
    ) -> str:
        from services.automation.environment_discovery import get_environment_discovery

        env = get_environment_discovery()
        if action == "wallpaper_pick_manual":
            picked = env.open_native_image_picker()
            if picked.get("success") and picked.get("path"):
                p = Path(picked["path"])
                cand = {"index": 1, "filename": p.name, "full_path": str(p), "source_folder": p.parent.name}
                self._pending_action = PendingAction(
                    action_name="apply_wallpaper",
                    pending_selection="wallpaper_confirm",
                    selected_candidate=cand,
                    created_at=time.monotonic(),
                )
                reply = f"Selected '{p.name}'. Would you like me to apply it as your desktop wallpaper?"
            elif picked.get("cancelled"):
                reply = "Wallpaper selection cancelled."
            else:
                nav = self.registry.execute("open_settings_page", {"target": "personalization_background"})
                reply = f"{picked.get('message', '')} {nav.message}".strip()
            self._deliver_reply(reply, speak=speak)
            self._record_turn(user_text, status="success", response_time_ms=(time.perf_counter() - turn_start) * 1000.0, execution_source="oblique_ai")
            return reply

        cands = [c.to_dict() for c in env.discover_wallpaper_images(limit=8)]
        if not cands:
            picked = env.open_native_image_picker()
            if picked.get("success") and picked.get("path"):
                p = Path(picked["path"])
                self._pending_action = PendingAction(
                    action_name="apply_wallpaper",
                    pending_selection="wallpaper_confirm",
                    selected_candidate={"filename": p.name, "full_path": str(p), "source_folder": p.parent.name},
                    created_at=time.monotonic(),
                )
                reply = f"No preset wallpapers found, so I opened the image picker. Selected '{p.name}'. Would you like me to apply it?"
            else:
                nav = self.registry.execute("open_settings_page", {"target": "personalization_background"})
                reply = f"No wallpaper images were discovered in Pictures, Desktop, or Downloads. {nav.message}".strip()
            self._deliver_reply(reply, speak=speak)
            self._record_turn(user_text, status="success", response_time_ms=(time.perf_counter() - turn_start) * 1000.0, execution_source="oblique_ai")
            return reply

        self._pending_action = PendingAction(
            action_name="apply_wallpaper",
            pending_selection="wallpaper_choice",
            candidates=cands,
            created_at=time.monotonic(),
        )
        lines = [f"I found {len(cands)} image(s) that can be used as wallpapers. Choose one by number or say 'let me choose':"]
        for c in cands[:6]:
            lines.append(f"{c['index']}. {c['filename']} ({c['source_folder']})")
        reply = "\n".join(lines)
        self._deliver_reply(reply, speak=speak)
        self._record_turn(user_text, status="success", response_time_ms=(time.perf_counter() - turn_start) * 1000.0, execution_source="oblique_ai")
        return reply

    def _try_handle_pending_env_action(
        self,
        *,
        user_text: str,
        turn_start: float,
        speak: bool,
    ) -> tuple[bool, str]:
        pending = self._pending_action
        assert pending is not None
        cleaned = " ".join((user_text or "").strip().split()).rstrip(".!?")
        low = cleaned.lower()

        if low in {"cancel", "nevermind", "never mind", "stop", "no", "no thanks", "abort"}:
            self._pending_action = None
            reply = "Cancelled the pending operation."
            self._deliver_reply(reply, speak=speak)
            return True, reply

        if pending.pending_selection == "settings_followup":
            if re.search(r"\b(?:turn|switch)\s+it\s+(?:on|off)\b|\benable\s+it\b|\bdisable\s+it\b", low):
                target = str(pending.arguments.get("target") or "bluetooth")
                res = self.registry.execute("open_settings_page", {"target": target})
                self._pending_action = None
                reply = f"{res.message} Use the toggle in the opened Settings window to complete this change."
                self._deliver_reply(reply, speak=speak)
                return True, reply
            # Any unrelated input supersedes settings_followup
            self._pending_action = None
            return False, ""

        if pending.pending_selection == "wallpaper_confirm":
            if re.search(r"\b(?:yes|apply|confirm|ok|sure|do\s+it|হ্যাঁ)\b", low):
                cand = pending.selected_candidate or {}
                self._pending_action = None
                res = self.registry.execute(
                    "apply_wallpaper",
                    {"image_path": cand.get("full_path", "")},
                    confirmed=True,
                )
                reply = res.message
                self._deliver_reply(reply, speak=speak)
                self._record_turn(
                    user_text,
                    status="success" if res.status == CommandStatus.SUCCESS else "failed",
                    response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                    execution_source="oblique_ai",
                )
                return True, reply
            # Unrelated command supersedes
            self._pending_action = None
            return False, ""

        if pending.pending_selection == "wallpaper_choice":
            if "let me choose" in low or "manual" in low or "picker" in low:
                self._pending_action = None
                reply = self._handle_wallpaper_workflow(
                    action="wallpaper_pick_manual",
                    user_text=user_text,
                    turn_start=turn_start,
                    speak=speak,
                )
                return True, reply

            # Parse ordinal / numeric / latest / filename selection
            chosen: Optional[Dict[str, Any]] = None
            ordinal_map = {
                "first": 1, "1st": 1,
                "second": 2, "2nd": 2,
                "third": 3, "3rd": 3,
                "fourth": 4, "4th": 4,
                "fifth": 5, "5th": 5,
                "latest": 1, "newest": 1, "recent": 1,
            }
            if low.isdigit():
                idx = int(low)
                chosen = next((c for c in pending.candidates if c.get("index") == idx), None)
            if chosen is None:
                for word, idx in ordinal_map.items():
                    if re.search(rf"\b{word}\b", low):
                        chosen = next((c for c in pending.candidates if c.get("index") == idx), None)
                        break
            if chosen is None and ("এই ছবিটা" in cleaned or "select" in low or "choose" in low):
                # Filename match if mentioned
                for c in pending.candidates:
                    if str(c.get("filename", "")).lower() in low:
                        chosen = c
                        break

            if chosen is None:
                # If it's a new explicit command (e.g. "Open PowerShell"), supersede cleanly
                if self.fast_matcher.match(user_text) is not None or self.nlu.parse(user_text).decision in {"execute", "reply"}:
                    self._pending_action = None
                    return False, ""
                reply = "Please choose a wallpaper number (e.g. 'select the second one'), say 'let me choose', or say 'cancel'."
                self._deliver_reply(reply, speak=speak)
                return True, reply

            # If user explicitly said "apply <filename/option>", apply after confirmation or ask
            pending.selected_candidate = chosen
            pending.pending_selection = "wallpaper_confirm"
            reply = f"Selected '{chosen['filename']}' ({chosen['source_folder']}). Would you like me to apply it?"
            self._deliver_reply(reply, speak=speak)
            return True, reply

        return False, ""

    def _intent_to_command(self, intent: StructuredIntent) -> tuple[str, Dict[str, Any]]:
        if intent.action == "maximize_window":
            return "maximize_window", dict(intent.parameters)

        if intent.action == "open_website_direct":
            args = {"url": intent.parameters.get("url", "https://www.bing.com")}
            if intent.browser:
                args["browser"] = intent.browser
            if intent.profile:
                args["profile_name"] = intent.profile
            return "open_website", args

        if intent.target_category == "discovered_app":
            return "launch_application", {"app_name": intent.target}

        if intent.action in {"search_pdfs", "search_documents"}:
            args = dict(intent.parameters)
            if intent.folder:
                args["folder"] = intent.folder
            return intent.action, args

        if intent.action == "search" or intent.search_provider:
            query = intent.target
            ent = self.nlu.registry.get(intent.target)
            if ent is not None and ent.category == "website":
                query = ent.entity_id
            args = {
                "query": query,
                "search_provider": intent.search_provider or "google",
            }
            if intent.browser:
                args["browser"] = intent.browser
            if intent.profile:
                args["profile_name"] = intent.profile
            return "search_web", args

        ent = self.nlu.registry.get(intent.target)
        if ent is not None:
            if ent.category == "website":
                args = {"url": ent.official_url or ent.entity_id}
                if intent.browser:
                    args["browser"] = intent.browser
                if intent.profile:
                    args["profile_name"] = intent.profile
                return "open_website", args
            if ent.category == "browser" and ent.entity_id == "chrome":
                args = {"profile_name": intent.profile} if intent.profile else {}
                return "open_chrome", args
            if ent.category in {"browser", "application"}:
                return "launch_application", {"app_name": ent.entity_id}
            if ent.category == "folder":
                return "open_folder", {"folder": ent.entity_id}

        return "", {}

    def _try_handle_pending_chrome_profile(
        self,
        *,
        user_text: str,
        turn_start: float,
        speak: bool,
        confirm_callback: Optional[ConfirmCallback],
    ) -> tuple[bool, str]:
        pending = self._pending_action
        assert pending is not None

        cleaned = " ".join((user_text or "").strip().split()).rstrip(".!")
        if cleaned.lower() in {"cancel", "nevermind", "never mind", "stop", "stop that task", "cancel previous operation", "abort"}:
            self._pending_action = None
            reply = f"Cancelled pending {pending.action_name}."
            self.capture.record_interaction(
                session_id=self.session_id,
                user_command=user_text,
                normalized_intent=pending.action_name,
                action_name=pending.action_name,
                action_params=pending.arguments,
                status="skipped",
                first_attempt_success=False,
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                execution_source="oblique_ai",
            )
            self._deliver_reply(reply, speak=speak)
            return True, reply

        # 1. Check if user actually issued a NEW deterministic command (e.g. "Open PowerShell", "Find my latest PDF")
        if self.fast_matcher.match(user_text) is not None:
            self._pending_action = None
            return False, ""

        # 2. Check if user gave conversational feedback / frustration ("totally dumb you are") or a fuzzy command
        nlu_probe = self.nlu.parse(user_text, user_name=self._user_label())
        if nlu_probe.decision in {"reply", "execute", "clarify"}:
            self._pending_action = None
            return False, ""

        matched = self._match_pending_profile(cleaned, pending.available_profiles)
        if matched is None:
            # Ambiguous or invalid selection: preserve pending action, do NOT call Groq/Gemini
            available_labels = ", ".join(
                f"{idx}. {p.get('display_name', '')} ({p.get('directory', '')})"
                for idx, p in enumerate(pending.available_profiles, start=1)
            )
            reply = (
                f"Could not uniquely match Chrome profile '{cleaned}'. "
                f"Please choose by number or name ({available_labels}), or say 'cancel'."
            )
            self._deliver_reply(reply, speak=speak)
            return True, reply

        resumed_args = dict(pending.arguments)
        resumed_args["profile_name"] = matched["directory"]
        self.session_selected_profile = str(matched["directory"])
        resumed_action = pending.action_name
        self._pending_action = None
        self._update_nlu_context_from_fast_match(resumed_action, resumed_args)

        reply = self._execute_fast_path(
            user_text=user_text,
            action_name=resumed_action,
            arguments=resumed_args,
            turn_start=turn_start,
            speak=speak,
            confirm_callback=confirm_callback,
        )
        return True, reply

    @staticmethod
    def _match_pending_profile(
        selection: str,
        available_profiles: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        req = (selection or "").strip().lower()
        if not req or not available_profiles:
            return None

        # 0. Numeric selection ("1", "2", ...)
        if req.isdigit():
            idx = int(req) - 1
            if 0 <= idx < len(available_profiles):
                return available_profiles[idx]

        # 1. Exact "Display Name (Directory)" match
        paren = [
            p
            for p in available_profiles
            if f"{p.get('display_name', '')} ({p.get('directory', '')})".lower() == req
        ]
        if len(paren) == 1:
            return paren[0]

        # 2. Exact directory or alias match
        exact_dir_or_alias = [
            p
            for p in available_profiles
            if str(p.get("directory", "")).lower() == req
            or (p.get("alias") and str(p.get("alias", "")).lower() == req)
        ]
        if len(exact_dir_or_alias) == 1:
            return exact_dir_or_alias[0]

        # 3. Exact display name match (only if unique!)
        exact_name = [
            p
            for p in available_profiles
            if str(p.get("display_name", "")).lower() == req
        ]
        if len(exact_name) == 1:
            return exact_name[0]

        return None

    def _handle_function_calls(
        self,
        *,
        user_text: str,
        messages: list[dict[str, str]],
        calls: list,
        model_content: Optional[object] = None,
        turn_start: float,
        speak: bool,
        confirm_callback: Optional[ConfirmCallback],
        execution_source: str = "gemini_tool",
        fallback_used: bool = False,
    ) -> str:
        results: list[tuple[str, dict, CommandResult]] = []
        needs_followup = False

        for call in calls:
            exec_start = time.perf_counter()
            cmd_result = self.registry.execute(call.name, call.args)

            if cmd_result.status == CommandStatus.PENDING_CONFIRMATION:
                approved = self._ask_confirmation(call.name, call.args, confirm_callback)
                if approved:
                    cmd_result = self.registry.execute(call.name, call.args, confirmed=True)
                else:
                    cmd_result = CommandResult(
                        status=CommandStatus.SKIPPED,
                        message=f"Cancelled '{call.name}' as requested.",
                        data={"command": call.name, "arguments": call.args},
                    )

            exec_ms = (time.perf_counter() - exec_start) * 1000.0
            results.append((call.name, call.args, cmd_result))
            self.session_actions.append(call.name)

            if cmd_result.needs_followup_reasoning and cmd_result.status == CommandStatus.SUCCESS:
                needs_followup = True

            self.capture.record_interaction(
                session_id=self.session_id,
                user_command=user_text,
                normalized_intent=call.name,
                action_name=call.name,
                action_params=call.args,
                status=cmd_result.status.value,
                first_attempt_success=(cmd_result.status == CommandStatus.SUCCESS),
                response_time_ms=(time.perf_counter() - turn_start) * 1000.0,
                execution_time_ms=exec_ms,
                error_message="" if cmd_result.status == CommandStatus.SUCCESS else cmd_result.message,
                execution_source=execution_source,
                fallback_used=fallback_used,
            )

            if cmd_result.status == CommandStatus.SUCCESS:
                self.experience_memory.distill_cloud_experience(
                    raw_command=user_text,
                    tool_name=call.name,
                    tool_args=call.args,
                    source_provider=execution_source,
                    result_summary=cmd_result.message,
                    verified=True,
                )
            elif cmd_result.status == CommandStatus.FAILED:
                self.experience_memory.record_failure(
                    raw_command=user_text,
                    tool_name=call.name,
                    error_message=cmd_result.message,
                )

        # Low-latency path: return deterministic confirmation directly without a second Gemini call
        if not needs_followup:
            reply = " ".join(r.message for _, _, r in results if r.message).strip()
            self._deliver_reply(reply, speak=speak)
            return reply

        # Follow-up reasoning only when interpreting retrieved data (e.g. file search / read)
        try:
            tool_responses = [
                {
                    "name": name,
                    "call_id": getattr(calls[idx], "call_id", None) if idx < len(calls) else None,
                    "response": {
                        "status": res.status.value,
                        "message": res.message,
                        "data": res.data,
                    },
                }
                for idx, (name, _, res) in enumerate(results)
            ]
            if execution_source == "ollama" and self.provider_manager.fallback is not None:
                tool_summary = json.dumps(
                    [
                        {"action": name, "status": res.status.value, "message": res.message, "data": res.data}
                        for name, _, res in results
                    ],
                    ensure_ascii=False,
                )
                followup_messages = list(messages)
                followup_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Tool execution results:\n{tool_summary}\n\n"
                            "Summarize these results clearly and concisely for the user."
                        ),
                    }
                )
                reply = self.provider_manager.fallback.chat(followup_messages)
            elif execution_source == "groq" and model_content is not None and hasattr(self.groq, "continue_with_tool_results"):
                reply = self.groq.continue_with_tool_results(
                    messages,
                    model_content=model_content,
                    tool_responses=tool_responses,
                )
            elif model_content is not None and hasattr(self.llm, "continue_with_tool_results"):
                reply = self.llm.continue_with_tool_results(
                    messages,
                    model_content=model_content,
                    tool_responses=tool_responses,
                )
            else:
                tool_summary = json.dumps(
                    [
                        {"action": name, "status": res.status.value, "message": res.message, "data": res.data}
                        for name, _, res in results
                    ],
                    ensure_ascii=False,
                )
                followup_messages = list(messages)
                followup_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Tool execution results:\n{tool_summary}\n\n"
                            "Summarize these results clearly and concisely for the user."
                        ),
                    }
                )
                reply = self.llm.chat(followup_messages)
        except (GeminiError, GroqError, OllamaError) as exc:
            logger.warning("Follow-up AI call failed (%s); falling back to tool output.", exc)
            reply = " ".join(r.message for _, _, r in results if r.message).strip()

        self._deliver_reply(reply, speak=speak)
        return reply

    def _ask_confirmation(
        self,
        action_name: str,
        arguments: dict,
        confirm_callback: Optional[ConfirmCallback],
    ) -> bool:
        if confirm_callback is not None:
            return bool(confirm_callback(action_name, arguments))
        try:
            answer = input(
                f"\n[Confirmation Required] Allow '{action_name}' with {arguments}? (y/N): "
            ).strip().lower()
            return answer in {"y", "yes"}
        except (EOFError, KeyboardInterrupt):
            return False

    def _deliver_reply(self, reply: str, *, speak: bool) -> None:
        if not reply:
            return
        if speak and self.speaker:
            self._safe_speak(reply)
        else:
            print(f"\nMehek: {reply}")

    def _record_turn(
        self,
        user_text: str,
        *,
        status: str,
        response_time_ms: float,
        error: str = "",
        execution_source: str = "gemini_chat",
        fallback_used: bool = False,
    ) -> None:
        try:
            self.capture.record_interaction(
                session_id=self.session_id,
                user_command=user_text,
                status=status,
                first_attempt_success=(status == "success"),
                response_time_ms=response_time_ms,
                error_message=error,
                execution_source=execution_source,
                fallback_used=fallback_used,
            )
        except Exception as exc:
            logger.warning("Behavioural capture warning: %s", exc)

    # ------------------------------------------------------------------ #
    # Prompt building                                                    #
    # ------------------------------------------------------------------ #

    def _build_prompt_messages(self, text: str) -> list[dict[str, str]]:
        messages = self._build_system_messages()

        profile_context = self.memory.get_profile_context()
        if profile_context:
            messages.append({"role": "system", "content": profile_context})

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

    def _build_system_messages(self) -> list[dict[str, str]]:
        extensions = self.personalization.get_prompt_extensions()
        ext_block = ""
        if extensions:
            ext_block = "\n\nApproved personalization guidelines:\n" + "\n".join(
                f"- {ext}" for ext in extensions
            )

        system_prompt = f"""
You are Mehek, a cloud-powered, voice-enabled personal AI companion.

Personality:
- warm, caring, supportive, and naturally human-like.
- calm, attentive, and concise (1 to 3 short sentences unless more detail is requested).
- do not use emojis or markdown formatting unless the user asks for it.

Action execution rules:
- When the user asks to open an app, search Google, open a website, open a folder, find a document, take a screenshot, or read/list/modify files, use the provided function declarations directly.
- Never invent or guess file paths or system results.
- Only call tools that are explicitly needed for the user's request.

Memory rules:
- A user profile block may be provided. Those facts are authoritative.
- Address the user by the name stored in their profile, or "you" if none is stored.
- Never invent personal details.
{ext_block}
""".strip()

        return [{"role": "system", "content": system_prompt}]

    # ------------------------------------------------------------------ #
    # CLI management commands                                            #
    # ------------------------------------------------------------------ #

    def _handle_cli_command(self, cmd: str) -> None:
        parts = cmd.strip().split(maxsplit=1)
        verb = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if verb == "/help":
            print(
                "\nCommands:\n"
                "  /analytics         Show quantitative behavioural metrics\n"
                "  /analyze           Run improvement proposal analysis cycle\n"
                "  /proposals         List pending improvement proposals\n"
                "  /approve <id>      Approve and apply a proposal\n"
                "  /reject <id>       Reject a proposal\n"
                "  /actions           List registered system actions"
            )
        elif verb == "/analytics":
            summary = self.analytics.compute_summary()
            print("\n" + json.dumps(summary.to_dict(), indent=2))
        elif verb == "/analyze":
            created = self.personalization.run_analysis_cycle()
            print(f"\nGenerated {len(created)} new proposal(s).")
        elif verb == "/proposals":
            pending = self.personalization.list_proposals(status="pending")
            if not pending:
                print("\nNo pending improvement proposals.")
            else:
                for p in pending:
                    print(f"  [{p.proposal_id}] ({p.category}) {p.title} — {p.rationale}")
        elif verb == "/approve" and arg:
            res = self.personalization.approve_proposal(arg)
            print(f"\nApproved: {res.title}" if res else f"\nProposal '{arg}' not found.")
        elif verb == "/reject" and arg:
            res = self.personalization.reject_proposal(arg)
            print(f"\nRejected: {res.title}" if res else f"\nProposal '{arg}' not found.")
        elif verb == "/actions":
            print("\nRegistered actions:", ", ".join(self.registry.list_commands()))
        elif verb == "/budget":
            print("\n" + json.dumps(self.budget.get_summary(), indent=2))
        else:
            print("\nUnknown command. Type /help for available commands.")

    # ------------------------------------------------------------------ #
    # Memory & History                                                   #
    # ------------------------------------------------------------------ #

    def _remember(self, user_text: str) -> None:
        try:
            self.memory.observe(user_text, metadata={"source": "voice" if self.voice_enabled else "text"})
        except Exception as exc:
            logger.warning("Memory warning: %s", exc)

    def _add_to_history(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.MAX_HISTORY_MESSAGES:
            self.history = self.history[-self.MAX_HISTORY_MESSAGES :]

    def _maybe_refresh_session_summary(self) -> None:
        if self.turn_count > 0 and self.turn_count % self.SUMMARY_REFRESH_TURNS == 0:
            self._refresh_session_summary()

    def _refresh_session_summary(self) -> None:
        if not self.llm.is_configured() or not self.history:
            return
        recent_history = self.history[-10:]
        transcript = self._format_history_for_summary(recent_history)
        summary_prompt = [
            {
                "role": "system",
                "content": (
                    "Summarize the important facts, preferences, goals, "
                    "and ongoing topics from this conversation. Keep it short and clear."
                ),
            },
            {"role": "user", "content": transcript},
        ]
        try:
            summary = self.llm.chat(summary_prompt)
            if summary:
                self.session_memory.update_summary(summary)
        except Exception as exc:
            logger.warning("Summary warning: %s", exc)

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
        if not self.speaker:
            print(f"\nMehek: {text}")
            return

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
            logger.warning("Voice warning: %s", exc)
            print(f"\nMehek: {display_text}")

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

    def _reveal_text(self, text: str, playback, duration_seconds: float) -> None:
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
        if self.speech_queue:
            self.speech_queue.stop()
        if self.speaker:
            self.speaker.stop()

    def _interrupt_speech(self) -> None:
        self._reply_cancelled.set()
        if self.speech_queue:
            self.speech_queue.stop()
        if self.speaker:
            self.speaker.stop()

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _user_label(self) -> str:
        profile = self.memory.get_profile()
        return str(profile.get("nickname") or profile.get("name") or "").strip() or "you"

    @classmethod
    def _is_exit_command(cls, text: str) -> bool:
        lower_text = text.lower()
        return any(
            re.search(r"\b" + re.escape(phrase) + r"\b", lower_text)
            for phrase in cls.EXIT_COMMANDS
        )
