# configs/settings.py
"""
Central settings object for Mehek.

Usage anywhere in the project:
    from configs.settings import settings
    print(settings.gemini_model)
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    _explicit_env = os.getenv("MEHEK_ENV_FILE", "").strip()
    if _explicit_env and Path(_explicit_env).exists():
        load_dotenv(_explicit_env)
    else:
        _appdata_env = Path(os.environ.get("APPDATA", "")) / "Mehek" / ".env"
        try:
            if _appdata_env.exists():
                load_dotenv(_appdata_env)
        except OSError:
            pass
        load_dotenv()
except ImportError:
    pass  # dotenv is optional; values can come from real env vars


class Settings:
    """
    Reads environment variables and exposes them as typed properties.
    Keeps all config in one place so nothing is scattered across files.
    """

    # ── Google Gemini ─────────────────────────────────────────────────────────

    @property
    def gemini_api_key(self) -> str:
        return os.getenv("GEMINI_API_KEY", "").strip()

    @property
    def has_gemini_api_key(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def gemini_model(self) -> str:
        return os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()

    @property
    def gemini_vision_model(self) -> str:
        return os.getenv("GEMINI_VISION_MODEL", self.gemini_model).strip()

    @property
    def gemini_temperature(self) -> float:
        return float(os.getenv("GEMINI_TEMPERATURE", "0.4"))

    @property
    def gemini_max_tokens(self) -> int:
        return int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1200"))

    @property
    def gemini_timeout_seconds(self) -> float:
        return float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))

    @property
    def gemini_max_retries(self) -> int:
        return max(0, int(os.getenv("GEMINI_MAX_RETRIES", "2")))

    # ── Groq Cloud AI ─────────────────────────────────────────────────────────

    @property
    def groq_api_key(self) -> str:
        return os.getenv("GROQ_API_KEY", "").strip()

    @property
    def has_groq_api_key(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def groq_model(self) -> str:
        return os.getenv("GROQ_MODEL", "").strip() or "llama-3.3-70b-versatile"

    @property
    def groq_enabled(self) -> bool:
        return os.getenv("GROQ_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def groq_free_tier_only(self) -> bool:
        return os.getenv("GROQ_FREE_TIER_ONLY", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def groq_daily_request_limit(self) -> int:
        return max(1, int(os.getenv("GROQ_DAILY_REQUEST_LIMIT", "250")))

    @property
    def groq_timeout_seconds(self) -> float:
        return float(os.getenv("GROQ_TIMEOUT_SECONDS", "25"))

    @property
    def groq_chat_models(self) -> list[str]:
        raw = os.getenv(
            "GROQ_CHAT_MODELS",
            "openai/gpt-oss-20b,qwen/qwen3.8-27b,openai/gpt-oss-120b",
        )
        models = [m.strip() for m in raw.split(",") if m.strip()]
        primary = os.getenv("GROQ_MODEL", "").strip()
        if primary and primary not in models:
            models.insert(0, primary)
        return models or ["openai/gpt-oss-20b"]

    @property
    def groq_model_general(self) -> str:
        return os.getenv("GROQ_MODEL_GENERAL", "").strip() or "openai/gpt-oss-20b"

    @property
    def groq_model_multilingual(self) -> str:
        return os.getenv("GROQ_MODEL_MULTILINGUAL", "").strip() or "qwen/qwen3.8-27b"

    @property
    def groq_model_complex(self) -> str:
        return os.getenv("GROQ_MODEL_COMPLEX", "").strip() or "openai/gpt-oss-120b"

    @property
    def groq_prompt_guard_enabled(self) -> bool:
        return os.getenv("GROQ_PROMPT_GUARD_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def groq_prompt_guard_model(self) -> str:
        return os.getenv("GROQ_PROMPT_GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m").strip()

    @property
    def groq_enable_model_discovery(self) -> bool:
        return os.getenv("GROQ_ENABLE_MODEL_DISCOVERY", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def groq_enable_multi_model_routing(self) -> bool:
        return os.getenv("GROQ_ENABLE_MULTI_MODEL_ROUTING", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def groq_enable_quota_aware_routing(self) -> bool:
        return os.getenv("GROQ_ENABLE_QUOTA_AWARE_ROUTING", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def groq_model_selection_policy(self) -> str:
        return os.getenv("GROQ_MODEL_SELECTION_POLICY", "capability_and_quota").strip().lower()

    @property
    def groq_per_model_rpm_soft_limit(self) -> int:
        return max(1, int(os.getenv("GROQ_PER_MODEL_RPM_SOFT_LIMIT", "8")))

    @property
    def groq_per_model_rpd_soft_limit(self) -> int:
        return max(1, int(os.getenv("GROQ_PER_MODEL_RPD_SOFT_LIMIT", "80")))

    # ── Multi-Engine AI & Zero-Cost Protection ────────────────────────────────

    @property
    def ai_primary_provider(self) -> str:
        return os.getenv("AI_PRIMARY_PROVIDER", "gemini").strip().lower()

    @property
    def ai_fallback_provider(self) -> str:
        return os.getenv("AI_FALLBACK_PROVIDER", "ollama").strip().lower()

    @property
    def operation_mode(self) -> str:
        raw = os.getenv("MEHEK_OPERATION_MODE", "adaptive").strip().lower()
        return raw if raw in {"internet", "private", "adaptive"} else "adaptive"

    @property
    def ollama_enabled(self) -> bool:
        return os.getenv("OLLAMA_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def local_fallback_enabled(self) -> bool:
        return os.getenv("LOCAL_FALLBACK_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def ollama_base_url(self) -> str:
        return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")

    @property
    def ollama_model(self) -> str:
        return os.getenv("OLLAMA_MODEL", "").strip()

    @property
    def ollama_temperature(self) -> float:
        try:
            return float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
        except ValueError:
            return 0.2

    @property
    def ollama_context(self) -> int:
        try:
            return max(512, int(os.getenv("OLLAMA_CONTEXT", "8192")))
        except ValueError:
            return 8192

    @property
    def ollama_connect_timeout_seconds(self) -> float:
        try:
            return max(1.0, float(os.getenv("OLLAMA_CONNECT_TIMEOUT_SECONDS", "5.0")))
        except ValueError:
            return 5.0

    @property
    def ollama_health_timeout_seconds(self) -> float:
        try:
            return max(1.0, float(os.getenv("OLLAMA_HEALTH_TIMEOUT_SECONDS", "3.0")))
        except ValueError:
            return 3.0

    @property
    def ollama_inference_timeout_seconds(self) -> float:
        try:
            return max(15.0, float(os.getenv("OLLAMA_INFERENCE_TIMEOUT_SECONDS", "180.0")))
        except ValueError:
            return 180.0

    @property
    def gemini_enabled(self) -> bool:
        return os.getenv("GEMINI_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def gemini_free_tier_only(self) -> bool:
        return os.getenv("GEMINI_FREE_TIER_ONLY", "true").strip().lower() in {"1", "true", "yes", "on"}

    @property
    def gemini_daily_request_limit(self) -> int:
        return max(1, int(os.getenv("GEMINI_DAILY_REQUEST_LIMIT", "250")))

    @property
    def usage_budget_path(self) -> Path:
        return Path(os.getenv("GEMINI_USAGE_FILE", str(self.data_root / "behaviour" / "usage_budget.json")))

    # ── Voice ─────────────────────────────────────────────────────────────────

    @property
    def wake_word(self) -> str:
        return os.getenv("MEHEK_WAKE_WORD", "hey mehek").lower().strip()

    @property
    def voice_mode(self) -> bool:
        return os.getenv("MEHEK_VOICE_MODE", "true").lower() == "true"

    # ── Memory ────────────────────────────────────────────────────────────────

    @property
    def data_root(self) -> Path:
        custom = os.getenv("MEHEK_DATA_DIR", "").strip()
        return Path(custom) if custom else Path("data")

    @property
    def memory_dir(self) -> Path:
        return Path(os.getenv("MEHEK_MEMORY_DIR", str(self.data_root / "memory" / "chroma")))

    @property
    def memory_collection(self) -> str:
        return os.getenv("MEHEK_MEMORY_COLLECTION", "mehek_memory")

    # ── Behavioural Capture & Personalization ─────────────────────────────────

    @property
    def behaviour_db_path(self) -> Path:
        return Path(os.getenv("MEHEK_BEHAVIOUR_DB", str(self.data_root / "behaviour" / "behaviour.db")))

    @property
    def behaviour_retention_days(self) -> int:
        return max(1, int(os.getenv("MEHEK_BEHAVIOUR_RETENTION_DAYS", "90")))

    @property
    def store_raw_transcripts(self) -> bool:
        return os.getenv("MEHEK_STORE_RAW_TRANSCRIPTS", "false").lower() == "true"

    @property
    def personalization_dir(self) -> Path:
        return Path(os.getenv("MEHEK_PERSONALIZATION_DIR", str(self.data_root / "personalization")))

    # ── Behaviour ─────────────────────────────────────────────────────────────

    @property
    def debug(self) -> bool:
        return os.getenv("MEHEK_DEBUG", "false").lower() == "true"

    @property
    def confirm_risky(self) -> bool:
        return os.getenv("MEHEK_CONFIRM_RISKY", "true").lower() == "true"

    @property
    def action_timeout_seconds(self) -> float:
        return float(os.getenv("MEHEK_ACTION_TIMEOUT_SECONDS", "15"))

    # ── Data dirs ─────────────────────────────────────────────────────────────

    @property
    def screenshots_dir(self) -> Path:
        return self.data_root / "screenshots"

    @property
    def voice_dir(self) -> Path:
        return self.data_root / "voice"

    @property
    def logs_dir(self) -> Path:
        return self.data_root / "logs"

    def ensure_dirs(self) -> None:
        """Create all required data directories on first run."""
        for d in [
            self.memory_dir,
            self.behaviour_db_path.parent,
            self.personalization_dir,
            self.screenshots_dir,
            self.voice_dir,
            self.logs_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


# Singleton — import this everywhere
settings = Settings()
