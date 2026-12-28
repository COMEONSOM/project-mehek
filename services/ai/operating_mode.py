# services/ai/operating_mode.py
"""
Centralized Operating Mode Policy Manager for Only Mehek.

Enforces three persistent operating modes at every AI provider boundary:
- internet: Oblique AI -> Groq Multi-Model Pool -> Gemini (Ollama blocked)
- private:  Oblique AI -> Local Ollama / Qwen (All Cloud AI strictly blocked)
- adaptive: Oblique AI -> Groq Multi-Model Pool -> Gemini -> Local Ollama / Qwen
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs.settings import settings

VALID_MODES = ("internet", "private", "adaptive")

_MODE_ALLOWED: Dict[str, List[str]] = {
    "internet": ["oblique_ai", "groq", "gemini"],
    "private": ["oblique_ai", "ollama"],
    "adaptive": ["oblique_ai", "groq", "gemini", "ollama"],
}

_MODE_BLOCKED: Dict[str, List[str]] = {
    "internet": ["ollama"],
    "private": ["groq", "gemini"],
    "adaptive": [],
}


class OperatingModeManager:
    """Single source of truth for Only Mehek's active operating mode & provider permissions."""

    def __init__(self, *, storage_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.storage_path = storage_path or (
            settings.personalization_dir / "operating_mode.json"
        )
        self._mode: str = self._load_mode()

    def _load_mode(self) -> str:
        if self.storage_path.exists():
            try:
                data = json.loads(self.storage_path.read_text(encoding="utf-8"))
                saved = str(data.get("mode") or "").strip().lower()
                if saved in VALID_MODES:
                    return saved
            except Exception:
                pass
        return settings.operation_mode

    def _save_mode(self, mode: str) -> None:
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self.storage_path.write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_mode(self) -> str:
        with self._lock:
            return self._mode

    def set_mode(self, mode: str) -> str:
        normalized = (mode or "").strip().lower()
        if normalized not in VALID_MODES:
            raise ValueError(f"Unsupported operating mode {mode!r}. Expected one of {VALID_MODES}.")
        with self._lock:
            self._mode = normalized
            self._save_mode(normalized)
            return self._mode

    def get_allowed_providers(self) -> List[str]:
        return list(_MODE_ALLOWED[self.get_mode()])

    def get_blocked_providers(self) -> List[str]:
        return list(_MODE_BLOCKED[self.get_mode()])

    def is_provider_allowed(self, provider: str) -> bool:
        prov = (provider or "").strip().lower()
        return prov in _MODE_ALLOWED[self.get_mode()]

    def get_execution_priority(self) -> List[str]:
        return self.get_allowed_providers()

    def validate_provider_request(self, provider: str) -> tuple[bool, str]:
        prov = (provider or "").strip().lower()
        mode = self.get_mode()
        if prov in _MODE_ALLOWED[mode]:
            return True, ""
        if mode == "private" and prov in {"groq", "gemini"}:
            return False, f"External AI provider '{prov}' is strictly blocked in Private Mode."
        if mode == "internet" and prov == "ollama":
            return False, "Local Ollama/LLM inference is disabled in Internet Mode."
        return False, f"Provider '{prov}' is not permitted in {mode.upper()} Mode."

    def get_mode_status(self) -> Dict[str, Any]:
        mode = self.get_mode()
        return {
            "mode": mode,
            "allowed_providers": list(_MODE_ALLOWED[mode]),
            "blocked_providers": list(_MODE_BLOCKED[mode]),
            "execution_priority": list(_MODE_ALLOWED[mode]),
        }


_default_mode_manager: Optional[OperatingModeManager] = None


def get_operating_mode_manager() -> OperatingModeManager:
    global _default_mode_manager
    if _default_mode_manager is None:
        _default_mode_manager = OperatingModeManager()
    return _default_mode_manager
