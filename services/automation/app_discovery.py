# services/automation/app_discovery.py
"""
Dynamic Windows Application Discovery & Catalog.

Discovers installed applications safely from Windows Start Menu shortcuts,
App Paths registry keys, PATH executables, and targeted user program folders
without indiscriminate full-disk scanning.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import winreg
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from configs.settings import settings
from services.nlu.fuzzy import FuzzyMatcher, FuzzyMatchResult

_IGNORE_NAME_PATTERNS = re.compile(
    r"(uninstall|unins\d+|setup|installer|updater|update|repair|readme|help|manual|license|documentation|release notes)",
    re.IGNORECASE,
)

# Common human aliases for popular Windows apps so discovery + NLU stay natural.
_KNOWN_EXTRA_ALIASES: Dict[str, List[str]] = {
    "kdenlive": ["kdenlive", "kden live", "video editor"],
    "vscode": ["vscode", "vs code", "visual studio code", "code"],
    "notepad++": ["notepad++", "notepad plus plus", "npp"],
    "powershell": ["powershell", "windows powershell", "pwsh", "ps"],
    "command prompt": ["command prompt", "cmd", "terminal"],
    "windows terminal": ["windows terminal", "terminal", "wt"],
    "chrome": ["chrome", "google chrome", "googlechrome"],
    "edge": ["edge", "microsoft edge", "msedge"],
    "firefox": ["firefox", "mozilla firefox"],
    "vlc": ["vlc", "vlc media player"],
    "obs": ["obs", "obs studio"],
    "word": ["word", "microsoft word", "winword"],
    "excel": ["excel", "microsoft excel"],
    "powerpoint": ["powerpoint", "microsoft powerpoint", "powerpnt"],
    "gimp": ["gimp", "gnu image manipulation program"],
    "blender": ["blender", "blender 3d"],
    "audacity": ["audacity"],
    "7-zip": ["7-zip", "7zip", "7z"],
    "discord": ["discord"],
    "slack": ["slack"],
    "spotify": ["spotify"],
    "steam": ["steam"],
    "zoom": ["zoom", "zoom workplace"],
    "file explorer": ["file explorer", "explorer", "windows explorer"],
    "task manager": ["task manager", "taskmgr"],
    "settings": ["settings", "windows settings"],
    "control panel": ["control panel", "control"],
    "snipping tool": ["snipping tool", "snip"],
    "calculator": ["calculator", "calc"],
    "notepad": ["notepad"],
    "paint": ["paint", "mspaint"],
}


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return s or "app"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ApplicationRecord:
    application_id: str
    display_name: str
    aliases: List[str] = field(default_factory=list)
    launch_target: str = ""
    application_type: str = "desktop"  # "desktop" | "cli" | "system"
    discovery_source: str = "start_menu"
    verified: bool = True
    last_seen: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ApplicationRecord":
        return cls(
            application_id=str(data.get("application_id") or ""),
            display_name=str(data.get("display_name") or ""),
            aliases=list(data.get("aliases") or []),
            launch_target=str(data.get("launch_target") or ""),
            application_type=str(data.get("application_type") or "desktop"),
            discovery_source=str(data.get("discovery_source") or "start_menu"),
            verified=bool(data.get("verified", True)),
            last_seen=str(data.get("last_seen") or _now_iso()),
        )


class ApplicationCatalog:
    """Persistent, searchable catalog of discovered Windows applications."""

    def __init__(self, catalog_path: Optional[Path] = None) -> None:
        self.catalog_path = catalog_path or (
            settings.personalization_dir / "application_catalog.json"
        )
        self._records: Dict[str, ApplicationRecord] = {}
        self._fuzzy = FuzzyMatcher(high_threshold=0.86, medium_threshold=0.72, min_margin=0.04)
        self.load()

    def load(self) -> None:
        if not self.catalog_path.exists():
            return
        try:
            raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            items = raw.get("applications", []) if isinstance(raw, dict) else []
            for item in items:
                rec = ApplicationRecord.from_dict(item)
                if rec.application_id and rec.launch_target:
                    self._records[rec.application_id] = rec
        except Exception:
            self._records = {}

    def save(self) -> None:
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": _now_iso(),
            "count": len(self._records),
            "applications": [r.to_dict() for r in self._records.values()],
        }
        self.catalog_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def upsert(self, record: ApplicationRecord) -> None:
        existing = self._records.get(record.application_id)
        if existing:
            merged_aliases = list(
                dict.fromkeys(
                    [a.lower() for a in existing.aliases + record.aliases if a]
                )
            )
            record.aliases = merged_aliases
        else:
            record.aliases = list(dict.fromkeys([a.lower() for a in record.aliases if a]))
        self._records[record.application_id] = record

    def list_apps(self) -> List[ApplicationRecord]:
        return sorted(self._records.values(), key=lambda r: r.display_name.lower())

    def get(self, app_id: str) -> Optional[ApplicationRecord]:
        return self._records.get(app_id)

    def resolve(self, query: str) -> Optional[ApplicationRecord]:
        """Resolve a user-provided application name via exact, alias, or fuzzy match."""
        q = " ".join((query or "").strip().lower().split())
        if not q or not self._records:
            return None

        # 1. Exact id, display_name, or alias match
        for rec in self._records.values():
            if q == rec.application_id.lower() or q == rec.display_name.lower():
                return rec
            if q in [a.lower() for a in rec.aliases]:
                return rec

        # 2. Fuzzy match across display_name + aliases
        alias_map: Dict[str, Sequence[str]] = {
            rec.application_id: list(dict.fromkeys([rec.display_name.lower(), *rec.aliases]))
            for rec in self._records.values()
        }
        match: FuzzyMatchResult = self._fuzzy.match(q, alias_map)
        if match.best and match.confidence_level == "high":
            return self._records.get(match.best.entity)

        # 3. Substring fallback only when unambiguous and reasonably specific (>= 4 chars)
        if len(q) >= 4:
            substr_hits = [
                rec
                for rec in self._records.values()
                if q in rec.display_name.lower()
                or any(q in a.lower() for a in rec.aliases)
            ]
            if len(substr_hits) == 1:
                return substr_hits[0]

        return None


class AppDiscoveryEngine:
    """Discovers installed Windows applications from safe, standard OS locations."""

    def __init__(self, catalog: Optional[ApplicationCatalog] = None) -> None:
        self.catalog = catalog or ApplicationCatalog()

    def discover_all(self, *, save: bool = True) -> List[ApplicationRecord]:
        """Scan Start Menu shortcuts, App Paths registry, and PATH executables."""
        self._scan_start_menu()
        self._scan_app_paths_registry()
        self._scan_common_path_tools()
        if save:
            self.catalog.save()
        return self.catalog.list_apps()

    def resolve_or_discover(self, query: str) -> Optional[ApplicationRecord]:
        """Resolve from catalog; if missing, refresh discovery once and retry."""
        rec = self.catalog.resolve(query)
        if rec and self._verify_target_exists(rec.launch_target):
            return rec
        self.discover_all(save=True)
        rec = self.catalog.resolve(query)
        if rec and self._verify_target_exists(rec.launch_target):
            return rec
        return None

    @staticmethod
    def _verify_target_exists(target: str) -> bool:
        if not target:
            return False
        if os.path.exists(target):
            return True
        return shutil.which(target) is not None

    def _build_aliases(self, display_name: str, exe_stem: str = "") -> List[str]:
        base = " ".join(display_name.strip().lower().split())
        aliases = {base}
        # Strip common version/bitness suffixes like "(64-bit)" or "2024"
        cleaned = re.sub(r"\s*\([^)]*\)", "", base).strip()
        if cleaned:
            aliases.add(cleaned)
        if exe_stem:
            aliases.add(exe_stem.strip().lower())
        for key, extra in _KNOWN_EXTRA_ALIASES.items():
            if key in base or base in extra or (exe_stem and exe_stem.lower() == key):
                aliases.update(extra)
        return sorted(a for a in aliases if a)

    def _scan_start_menu(self) -> None:
        roots: List[Path] = []
        appdata = os.environ.get("APPDATA")
        programdata = os.environ.get("PROGRAMDATA")
        if appdata:
            roots.append(Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
        if programdata:
            roots.append(Path(programdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")

        for root in roots:
            if not root.exists():
                continue
            try:
                for lnk in root.rglob("*.lnk"):
                    name = lnk.stem.strip()
                    if not name or _IGNORE_NAME_PATTERNS.search(name):
                        continue
                    app_id = _slugify(name)
                    rec = ApplicationRecord(
                        application_id=app_id,
                        display_name=name,
                        aliases=self._build_aliases(name),
                        launch_target=str(lnk),
                        application_type="desktop",
                        discovery_source="start_menu",
                        verified=True,
                        last_seen=_now_iso(),
                    )
                    self.catalog.upsert(rec)
            except Exception:
                continue

    def _scan_app_paths_registry(self) -> None:
        subkey = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    count = winreg.QueryInfoKey(key)[0]
                    for idx in range(count):
                        try:
                            exe_name = winreg.EnumKey(key, idx)
                            with winreg.OpenKey(key, exe_name) as app_key:
                                val, _ = winreg.QueryValueEx(app_key, "")
                            target = str(val or "").strip().strip('"')
                            if not target or not os.path.exists(target):
                                continue
                            stem = Path(exe_name).stem
                            if _IGNORE_NAME_PATTERNS.search(stem):
                                continue
                            app_id = _slugify(stem)
                            rec = ApplicationRecord(
                                application_id=app_id,
                                display_name=stem,
                                aliases=self._build_aliases(stem, stem),
                                launch_target=target,
                                application_type="desktop",
                                discovery_source="app_paths",
                                verified=True,
                                last_seen=_now_iso(),
                            )
                            self.catalog.upsert(rec)
                        except OSError:
                            continue
            except OSError:
                continue

    def _scan_common_path_tools(self) -> None:
        candidates = [
            ("PowerShell", "powershell.exe"),
            ("Command Prompt", "cmd.exe"),
            ("Windows Terminal", "wt.exe"),
            ("Notepad", "notepad.exe"),
            ("Calculator", "calc.exe"),
            ("Paint", "mspaint.exe"),
            ("Task Manager", "taskmgr.exe"),
            ("Control Panel", "control.exe"),
            ("File Explorer", "explorer.exe"),
            ("Snipping Tool", "SnippingTool.exe"),
            ("VS Code", "code.cmd"),
            ("Git", "git.exe"),
            ("Python", "python.exe"),
        ]
        for display_name, exe_name in candidates:
            resolved = shutil.which(exe_name)
            if not resolved:
                continue
            app_id = _slugify(display_name)
            rec = ApplicationRecord(
                application_id=app_id,
                display_name=display_name,
                aliases=self._build_aliases(display_name, Path(exe_name).stem),
                launch_target=resolved,
                application_type="system" if exe_name.endswith(".exe") else "cli",
                discovery_source="path",
                verified=True,
                last_seen=_now_iso(),
            )
            self.catalog.upsert(rec)


_default_discovery: Optional[AppDiscoveryEngine] = None


def get_app_discovery() -> AppDiscoveryEngine:
    global _default_discovery
    if _default_discovery is None:
        _default_discovery = AppDiscoveryEngine()
        if not _default_discovery.catalog.list_apps():
            _default_discovery.discover_all(save=True)
    return _default_discovery
