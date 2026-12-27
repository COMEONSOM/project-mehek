# services/nlu/registry.py
"""
Configurable JSON-backed Entity & Alias Registry.

Avoids massive hardcoding by storing websites, browsers, search providers,
Windows applications, folders, and system operations in `entity_registry.json`,
preserving user-defined aliases across updates.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs.settings import settings


@dataclass
class EntityDefinition:
    entity_id: str
    category: str  # website | browser | search_provider | application | folder | system_op
    aliases: List[str] = field(default_factory=list)
    official_url: str = ""
    action_name: str = ""
    default_args: Dict[str, Any] = field(default_factory=dict)
    sensitive: bool = False


_DEFAULT_ENTITIES: Dict[str, Dict[str, Any]] = {
    # Websites
    "whatsapp": {
        "category": "website",
        "aliases": ["whatsapp", "whats app", "whatspp", "whatsap", "watsapp", "whatapp", "whatsapp web"],
        "official_url": "https://web.whatsapp.com",
        "action_name": "open_website",
    },
    "youtube": {
        "category": "website",
        "aliases": ["youtube", "you tube", "youtub", "youtbe", "yt"],
        "official_url": "https://www.youtube.com",
        "action_name": "open_website",
    },
    "instagram": {
        "category": "website",
        "aliases": ["instagram", "insta gram", "instgram", "insta"],
        "official_url": "https://www.instagram.com",
        "action_name": "open_website",
    },
    "facebook": {
        "category": "website",
        "aliases": ["facebook", "face book", "facebok", "fb"],
        "official_url": "https://www.facebook.com",
        "action_name": "open_website",
    },
    "gmail": {
        "category": "website",
        "aliases": ["gmail", "g mail", "google mail"],
        "official_url": "https://mail.google.com",
        "action_name": "open_website",
    },
    "google_drive": {
        "category": "website",
        "aliases": ["google drive", "drive", "gdrive"],
        "official_url": "https://drive.google.com",
        "action_name": "open_website",
    },
    "google_maps": {
        "category": "website",
        "aliases": ["google maps", "maps"],
        "official_url": "https://maps.google.com",
        "action_name": "open_website",
    },
    "linkedin": {
        "category": "website",
        "aliases": ["linkedin", "linked in", "linkdin"],
        "official_url": "https://www.linkedin.com",
        "action_name": "open_website",
    },
    "github": {
        "category": "website",
        "aliases": ["github", "git hub", "githb"],
        "official_url": "https://github.com",
        "action_name": "open_website",
    },
    "google_ai_studio": {
        "category": "website",
        "aliases": ["google ai studio", "ai studio"],
        "official_url": "https://aistudio.google.com",
        "action_name": "open_website",
    },
    # Search Providers (distinct from browsers!)
    "google": {
        "category": "search_provider",
        "aliases": ["google", "google search", "gogle"],
        "official_url": "https://www.google.com",
        "action_name": "search_web",
    },
    "bing": {
        "category": "search_provider",
        "aliases": ["bing", "bing search", "microsoft bing"],
        "official_url": "https://www.bing.com",
        "action_name": "search_web",
    },
    "duckduckgo": {
        "category": "search_provider",
        "aliases": ["duckduckgo", "duck duck go", "ddg"],
        "official_url": "https://duckduckgo.com",
        "action_name": "search_web",
    },
    # Browsers
    "chrome": {
        "category": "browser",
        "aliases": ["chrome", "google chrome", "chrme", "chrom"],
        "action_name": "open_chrome",
    },
    "edge": {
        "category": "browser",
        "aliases": ["edge", "microsoft edge", "msedge", "ms edge"],
        "action_name": "launch_application",
    },
    "firefox": {
        "category": "browser",
        "aliases": ["firefox", "mozilla firefox", "fire fox"],
        "action_name": "launch_application",
    },
    # Windows Applications
    "explorer": {
        "category": "application",
        "aliases": ["file explorer", "explorer", "windows explorer"],
        "action_name": "launch_application",
    },
    "powershell": {
        "category": "application",
        "aliases": ["powershell", "power shell", "pwsh"],
        "action_name": "launch_application",
    },
    "cmd": {
        "category": "application",
        "aliases": ["cmd", "command prompt"],
        "action_name": "launch_application",
    },
    "terminal": {
        "category": "application",
        "aliases": ["terminal", "windows terminal"],
        "action_name": "launch_application",
    },
    "vscode": {
        "category": "application",
        "aliases": ["vscode", "vs code", "visual studio code", "code"],
        "action_name": "launch_application",
    },
    "notepad": {
        "category": "application",
        "aliases": ["notepad", "note pad"],
        "action_name": "launch_application",
    },
    "paint": {
        "category": "application",
        "aliases": ["paint", "mspaint"],
        "action_name": "launch_application",
    },
    "calculator": {
        "category": "application",
        "aliases": ["calculator", "calc"],
        "action_name": "launch_application",
    },
    "task_manager": {
        "category": "application",
        "aliases": ["task manager", "taskmgr"],
        "action_name": "launch_application",
    },
    "control_panel": {
        "category": "application",
        "aliases": ["control panel"],
        "action_name": "launch_application",
    },
    "settings": {
        "category": "application",
        "aliases": ["settings", "windows settings"],
        "action_name": "launch_application",
    },
    "snipping_tool": {
        "category": "application",
        "aliases": ["snipping tool", "snip tool"],
        "action_name": "launch_application",
    },
    "spotify": {
        "category": "application",
        "aliases": ["spotify", "spotfy"],
        "action_name": "launch_application",
    },
    # Folders
    "downloads": {
        "category": "folder",
        "aliases": ["downloads", "downloads folder", "download"],
        "action_name": "open_folder",
    },
    "documents": {
        "category": "folder",
        "aliases": ["documents", "documents folder", "my documents"],
        "action_name": "open_folder",
    },
    "desktop": {
        "category": "folder",
        "aliases": ["desktop", "desktop folder"],
        "action_name": "open_folder",
    },
    "pictures": {
        "category": "folder",
        "aliases": ["pictures", "pictures folder"],
        "action_name": "open_folder",
    },
}


class EntityRegistry:
    """Manages extensible entity definitions and aliases in JSON."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = (
            Path(path)
            if path is not None
            else settings.personalization_dir / "entity_registry.json"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entities: Dict[str, EntityDefinition] = {}
        self._load_and_seed()

    def _load_and_seed(self) -> None:
        existing_raw: Dict[str, Any] = {}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing_raw = loaded.get("entities", loaded)
            except Exception:
                existing_raw = {}

        changed = not self.path.exists()
        for eid, meta in _DEFAULT_ENTITIES.items():
            if eid not in existing_raw:
                existing_raw[eid] = dict(meta)
                changed = True

        self._entities = {}
        for eid, meta in existing_raw.items():
            if not isinstance(meta, dict):
                continue
            self._entities[eid] = EntityDefinition(
                entity_id=eid,
                category=str(meta.get("category", "website")),
                aliases=[str(a) for a in meta.get("aliases", [eid])],
                official_url=str(meta.get("official_url", "")),
                action_name=str(meta.get("action_name", "")),
                default_args=dict(meta.get("default_args", {})),
                sensitive=bool(meta.get("sensitive", False)),
            )

        if changed:
            self._save()

    def _save(self) -> None:
        payload = {
            "entities": {
                eid: {
                    "category": ent.category,
                    "aliases": ent.aliases,
                    "official_url": ent.official_url,
                    "action_name": ent.action_name,
                    "default_args": ent.default_args,
                    "sensitive": ent.sensitive,
                }
                for eid, ent in self._entities.items()
            }
        }
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def get(self, entity_id: str) -> Optional[EntityDefinition]:
        return self._entities.get(entity_id)

    def alias_map(self, *, categories: Optional[set[str]] = None) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for eid, ent in self._entities.items():
            if categories and ent.category not in categories:
                continue
            out[eid] = list(ent.aliases)
        return out

    def add_alias(self, entity_id: str, new_alias: str) -> bool:
        ent = self._entities.get(entity_id)
        cleaned = " ".join((new_alias or "").strip().lower().split())
        if not ent or not cleaned:
            return False
        if cleaned not in [a.lower() for a in ent.aliases]:
            ent.aliases.append(cleaned)
            self._save()
            return True
        return False

    def register_entity(self, entity: EntityDefinition) -> None:
        self._entities[entity.entity_id] = entity
        self._save()

    def list_entities(self) -> List[EntityDefinition]:
        return list(self._entities.values())
