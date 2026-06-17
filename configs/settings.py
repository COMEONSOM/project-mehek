# configs/settings.py
"""
Central settings object for Mehek.

Usage anywhere in the project:
    from configs.settings import settings
    print(settings.openai_model)
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional; values can come from real env vars


class Settings:
    """
    Reads environment variables once at import time and exposes
    them as typed properties.  Keeps all config in one place so
    nothing is scattered across files.
    """

    # ── OpenAI ────────────────────────────────────────────────────────────────

    @property
    def openai_api_key(self) -> str:
        val = os.getenv("OPENAI_API_KEY", "")
        if not val:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Add it to your .env file."
            )
        return val

    @property
    def openai_model(self) -> str:
        return os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    @property
    def openai_temperature(self) -> float:
        return float(os.getenv("OPENAI_TEMPERATURE", "0.3"))

    @property
    def openai_max_tokens(self) -> int:
        return int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "1200"))

    @property
    def openai_base_url(self) -> str | None:
        return os.getenv("OPENAI_BASE_URL") or None

    # ── Voice ─────────────────────────────────────────────────────────────────

    @property
    def transcribe_model(self) -> str:
        return os.getenv("OPENAI_TRANSCRIBE_MODEL", "whisper-1")

    @property
    def tts_model(self) -> str:
        return os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")

    @property
    def tts_voice(self) -> str:
        return os.getenv("OPENAI_TTS_VOICE", "nova")

    @property
    def wake_word(self) -> str:
        return os.getenv("MEHEK_WAKE_WORD", "hey mehek").lower().strip()

    # ── Memory ────────────────────────────────────────────────────────────────

    @property
    def memory_dir(self) -> Path:
        return Path(os.getenv("MEHEK_MEMORY_DIR", "data/embeddings"))

    @property
    def memory_collection(self) -> str:
        return os.getenv("MEHEK_MEMORY_COLLECTION", "mehek_memory")

    # ── Behaviour ─────────────────────────────────────────────────────────────

    @property
    def voice_mode(self) -> bool:
        return os.getenv("MEHEK_VOICE_MODE", "true").lower() == "true"

    @property
    def debug(self) -> bool:
        return os.getenv("MEHEK_DEBUG", "false").lower() == "true"

    @property
    def confirm_risky(self) -> bool:
        return os.getenv("MEHEK_CONFIRM_RISKY", "true").lower() == "true"

    # ── Data dirs ─────────────────────────────────────────────────────────────

    @property
    def screenshots_dir(self) -> Path:
        return Path("data/screenshots")

    @property
    def voice_dir(self) -> Path:
        return Path("data/voice")

    @property
    def logs_dir(self) -> Path:
        return Path("data/logs")

    def ensure_dirs(self) -> None:
        """Create all required data directories on first run."""
        for d in [
            self.memory_dir,
            self.screenshots_dir,
            self.voice_dir,
            self.logs_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


# Singleton — import this everywhere
settings = Settings()