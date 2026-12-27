"""
services/memory/session_memory.py

Per-session memory. Stores a rolling summary of the current conversation.

Unlike profile memory, this is NOT permanent — it resets when a new
session starts. It exists so Mehek stays coherent across many turns
within one session without the full history blowing up the context window.

Optionally persists to disk so it survives a crash-restart within the
same session day. Auto-clears if older than SESSION_MAX_AGE_HOURS.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

from configs.settings import settings

logger = logging.getLogger(__name__)

SESSION_PATH = Path("data/sessions/current_session.json")
SESSION_MAX_AGE_HOURS = 8


class SessionMemory:
    """
    A simple rolling summary of the current conversation.

    The orchestrator calls `update_summary()` every N turns with a fresh
    LLM-generated digest. The summary is injected into the system prompt
    so Mehek remembers context across turns.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else settings.data_root / "sessions" / "current_session.json"
        self._summary: str = ""
        self._started_at: datetime = datetime.now()
        self._load_if_recent()

    # ------------------------------------------------------------------ #
    #  Load / Save                                                         #
    # ------------------------------------------------------------------ #

    def _load_if_recent(self) -> None:
        """Load the last session summary only if it was written recently."""
        if not self._path.exists():
            return

        try:
            with self._path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            saved_at_str = data.get("saved_at", "")
            if not saved_at_str:
                return

            saved_at = datetime.fromisoformat(saved_at_str)
            age = datetime.now() - saved_at
            if age > timedelta(hours=SESSION_MAX_AGE_HOURS):
                logger.info("Session too old (%s). Discarding.", age)
                self._path.unlink(missing_ok=True)
                return

            self._summary = data.get("summary", "")
            self._started_at = saved_at
            if self._summary:
                logger.info("Resumed session summary (%d chars).", len(self._summary))

        except (json.JSONDecodeError, OSError, ValueError) as e:
            logger.warning("Could not load session memory: %s", e)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "summary": self._summary,
                        "saved_at": datetime.now().isoformat(),
                        "started_at": self._started_at.isoformat(),
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        except OSError as e:
            logger.error("Session save failed: %s", e)

    # ------------------------------------------------------------------ #
    #  API                                                                 #
    # ------------------------------------------------------------------ #

    def get_summary(self) -> str:
        return self._summary

    def update_summary(self, new_summary: str) -> None:
        self._summary = new_summary.strip()
        self._save()
        logger.info("Session summary updated (%d chars).", len(self._summary))

    def clear(self) -> None:
        self._summary = ""
        self._started_at = datetime.now()
        if self._path.exists():
            self._path.unlink(missing_ok=True)
        logger.info("Session memory cleared.")

    @property
    def has_summary(self) -> bool:
        return bool(self._summary)