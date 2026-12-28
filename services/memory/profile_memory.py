from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ProfileRecord:
    value: Any
    confidence: float = 1.0
    updated_at: str = ""
    source: str = ""
    locked: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "confidence": float(self.confidence),
            "updated_at": self.updated_at,
            "source": self.source,
            "locked": bool(self.locked),
        }


class ProfileMemory:
    DEFAULT_PATH = Path("data/memory/profile.json")
    AUTHORITATIVE_KEYS = {
        "name", "nickname", "preferred_name", "preferred_pronunciation",
        "preferred_spelling", "favorite_color", "location", "birthday",
        "timezone", "preferred_language",
    }

    KEY_ALIASES = {
        "pronunciation": "preferred_pronunciation",
        "preferred_name": "nickname",
        "favourite_color": "favorite_color",
        "favourite_colour": "favorite_color",
        "preferred_colour": "favorite_color",
        "spelling": "preferred_spelling",
        "colour": "favorite_color",
        "color": "favorite_color",
        "language": "preferred_language",
        "city": "location",
        "town": "location",
    }

    def __init__(self, storage_path: str | Path | None = None) -> None:
        self.storage_path = (
            Path(storage_path)
            if storage_path
            else settings.data_root / "memory" / "profile.json"
        )
        self.history_path = self.storage_path.with_name("profile_superseded.json")
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, ProfileRecord] = self._load()
        self._superseded: list[dict[str, Any]] = self._load_superseded()

    def _normalize_key(self, key: str) -> str:
        k = str(key or "").strip().lower()
        return self.KEY_ALIASES.get(k, k)

    def _load(self) -> dict[str, ProfileRecord]:
        if not self.storage_path.exists():
            return {}
        try:
            raw = self.storage_path.read_text(encoding="utf-8").strip()
            if not raw:
                return {}
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                return {}
            out: dict[str, ProfileRecord] = {}
            for key, value in payload.items():
                key = self._normalize_key(key)
                if isinstance(value, dict) and "value" in value:
                    out[key] = ProfileRecord(
                        value=value.get("value"),
                        confidence=float(value.get("confidence", 1.0)),
                        updated_at=str(value.get("updated_at", "")),
                        source=str(value.get("source", "")),
                        locked=bool(value.get("locked", key in self.AUTHORITATIVE_KEYS)),
                    )
                else:
                    out[key] = ProfileRecord(
                        value=value,
                        locked=key in self.AUTHORITATIVE_KEYS,
                    )
            return out
        except Exception as exc:
            logger.warning("ProfileMemory load failed: %s", exc)
            return {}

    def _save(self) -> None:
        try:
            payload = {k: v.to_json() for k, v in self._data.items()}
            self.storage_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.error("ProfileMemory save failed: %s", exc)

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def get(self) -> dict[str, Any]:
        return {k: v.value for k, v in self._data.items() if v.value is not None}

    def get_value(self, key: str, default: Any = "") -> Any:
        rec = self._data.get(self._normalize_key(key))
        return rec.value if rec and rec.value is not None else default

    def _load_superseded(self) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        try:
            raw = json.loads(self.history_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except Exception:
            return []

    def _save_superseded(self) -> None:
        try:
            self.history_path.write_text(
                json.dumps(self._superseded[-200:], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_superseded_history(self) -> list[dict[str, Any]]:
        return list(self._superseded)

    def update(self, facts: dict[str, Any], *, force: bool = False, source: str = "") -> dict[str, Any]:
        for key, value in (facts or {}).items():
            if value is None:
                continue

            key = self._normalize_key(key)
            existing = self._data.get(key)

            if existing and existing.locked and not force:
                continue

            if existing and str(existing.value) != str(value):
                self._superseded.append(
                    {
                        "key": key,
                        "previous_value": existing.value,
                        "new_value": value,
                        "superseded_at": self._now_iso(),
                        "source": source,
                    }
                )
                self._save_superseded()

            locked = key in self.AUTHORITATIVE_KEYS or bool(existing.locked if existing else False)

            self._data[key] = ProfileRecord(
                value=value,
                confidence=1.0,
                updated_at=self._now_iso(),
                source=source,
                locked=locked,
            )

        self._save()
        return self.get()

    def clear(self) -> None:
        self._data = {}
        self._save()

    def to_context(self) -> str:
        if not self._data:
            return ""

        lines = ["[User Profile — Authoritative Facts]"]
        preferred_order = [
            "name", "nickname", "preferred_pronunciation", "preferred_spelling",
            "favorite_color", "location", "birthday", "timezone", "preferred_language",
        ]

        seen: set[str] = set()
        for key in preferred_order:
            rec = self._data.get(key)
            if rec and rec.value is not None:
                lines.append(f"- {key}: {rec.value}")
                seen.add(key)

        for key, rec in self._data.items():
            if key in seen:
                continue
            if rec.value is not None:
                lines.append(f"- {key}: {rec.value}")

        lines.append("")
        lines.append("These facts are authoritative. Use them exactly as written. Do not guess alternatives.")
        return "\n".join(lines).strip()

    def remove_value(self, key: str, *, force: bool = False) -> bool:
        key = self._normalize_key(key)
        if key not in self._data:
            return False
        if self._data[key].locked and not force:
            return False
        del self._data[key]
        self._save()
        return True

    def is_locked(self, key: str) -> bool:
        rec = self._data.get(self._normalize_key(key))
        return bool(rec.locked) if rec else False
