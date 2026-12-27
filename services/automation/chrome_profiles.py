# services/automation/chrome_profiles.py
"""
Safe Google Chrome Profile & Alias Manager.

Reads ONLY non-sensitive Chrome profile metadata (display names and profile
directory names from Local State). Never accesses Chrome passwords, cookies,
tokens, or credential databases.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs.settings import settings

logger = logging.getLogger(__name__)

_CHROME_EXECUTABLES = [
    "chrome.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


@dataclass
class ChromeProfileInfo:
    directory: str
    display_name: str
    alias: str = ""
    gaia_name: str = ""


@dataclass
class ProfileResolution:
    resolved: bool
    profile: Optional[ChromeProfileInfo] = None
    needs_selection: bool = False
    available_profiles: List[ChromeProfileInfo] = field(default_factory=list)
    message: str = ""


class ChromeProfileManager:
    """
    Detects installed Chrome profiles from non-sensitive metadata and maps
    human-friendly aliases (Personal, Work, University, Openroot, etc.) and
    website preferences in `browser_profiles.json`.
    """

    def __init__(
        self,
        *,
        local_state_path: Optional[Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        self.local_state_path = (
            local_state_path
            if local_state_path is not None
            else local_app_data / "Google" / "Chrome" / "User Data" / "Local State"
        )
        self.config_path = (
            config_path
            if config_path is not None
            else settings.personalization_dir / "browser_profiles.json"
        )
        self.config_path.parent.mkdir(parents=True, exist_ok=True)

    def discover_profiles(self) -> List[ChromeProfileInfo]:
        """Read non-sensitive profile display names & directories from Chrome Local State."""
        if not self.local_state_path.exists():
            return []

        try:
            raw = json.loads(self.local_state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read Chrome Local State: %s", exc)
            return []

        info_cache = raw.get("profile", {}).get("info_cache", {})
        if not isinstance(info_cache, dict):
            return []

        config = self._load_config()
        aliases_by_dir = {
            v: k for k, v in config.get("aliases", {}).items() if isinstance(v, str)
        }

        profiles: List[ChromeProfileInfo] = []
        for dir_name, meta in info_cache.items():
            if not isinstance(meta, dict):
                continue
            display_name = str(meta.get("name") or dir_name).strip()
            gaia_name = str(meta.get("gaia_name") or "").strip()
            profiles.append(
                ChromeProfileInfo(
                    directory=str(dir_name),
                    display_name=display_name,
                    alias=aliases_by_dir.get(str(dir_name), ""),
                    gaia_name=gaia_name,
                )
            )

        profiles.sort(key=lambda p: p.directory.lower())
        return profiles

    def set_alias(self, alias: str, profile_directory: str) -> None:
        cfg = self._load_config()
        cfg.setdefault("aliases", {})[alias.strip().lower()] = profile_directory.strip()
        self._save_config(cfg)

    def set_default_profile(self, profile_directory: str) -> None:
        cfg = self._load_config()
        cfg["default_profile"] = profile_directory.strip()
        self._save_config(cfg)

    def map_website_profile(self, domain: str, profile_alias_or_dir: str) -> None:
        cfg = self._load_config()
        cfg.setdefault("website_mappings", {})[domain.strip().lower()] = profile_alias_or_dir.strip()
        self._save_config(cfg)

    def resolve_profile(
        self,
        requested: Optional[str] = None,
        *,
        website_domain: Optional[str] = None,
    ) -> ProfileResolution:
        """
        Resolve which Chrome profile to use without ever guessing randomly.
        """
        profiles = self.discover_profiles()
        cfg = self._load_config()
        aliases: Dict[str, str] = {
            str(k).lower(): str(v) for k, v in cfg.get("aliases", {}).items()
        }

        # 1. Explicit profile requested by user
        if requested and requested.strip():
            req = requested.strip().lower()
            target_dir = aliases.get(req)

            # Support "Display Name (Directory)" format, e.g. "Somnath (Default)"
            paren_matches = [
                p
                for p in profiles
                if f"{p.display_name} ({p.directory})".lower() == req
            ]
            if len(paren_matches) == 1:
                return ProfileResolution(resolved=True, profile=paren_matches[0], available_profiles=profiles)

            # Exact directory or alias match (unique)
            dir_or_alias_matches = [
                p
                for p in profiles
                if p.directory.lower() == req
                or (target_dir and p.directory.lower() == target_dir.lower())
                or (p.alias and p.alias.lower() == req)
            ]
            if len(dir_or_alias_matches) == 1:
                return ProfileResolution(resolved=True, profile=dir_or_alias_matches[0], available_profiles=profiles)

            # Display name match (guard against identical display names!)
            name_matches = [p for p in profiles if p.display_name.lower() == req]
            if len(name_matches) == 1:
                return ProfileResolution(resolved=True, profile=name_matches[0], available_profiles=profiles)
            if len(name_matches) > 1:
                dup_labels = ", ".join(f"{p.display_name} ({p.directory})" for p in name_matches)
                return ProfileResolution(
                    resolved=False,
                    needs_selection=True,
                    available_profiles=name_matches,
                    message=(
                        f"Multiple Chrome profiles share the name '{requested}': {dup_labels}. "
                        "Please specify the profile directory, e.g. 'Somnath (Default)'."
                    ),
                )

            available_labels = ", ".join(
                f"{p.display_name} ({p.directory})" for p in profiles
            ) or "none detected"
            return ProfileResolution(
                resolved=False,
                needs_selection=True,
                available_profiles=profiles,
                message=(
                    f"Chrome profile '{requested}' was not found. "
                    f"Available profiles: {available_labels}. Please choose one or say 'cancel'."
                ),
            )

        # 2. Website-specific mapping
        if website_domain:
            mapped = cfg.get("website_mappings", {}).get(website_domain.strip().lower())
            if mapped:
                res = self.resolve_profile(str(mapped))
                if res.resolved:
                    return res

        # 3. Configured default profile
        default_dir = str(cfg.get("default_profile") or "").strip()
        if default_dir:
            for p in profiles:
                if p.directory.lower() == default_dir.lower():
                    return ProfileResolution(resolved=True, profile=p, available_profiles=profiles)

        # 4. Single profile installed -> unambiguous
        if len(profiles) == 1:
            return ProfileResolution(resolved=True, profile=profiles[0], available_profiles=profiles)

        # 5. Multiple profiles and no default -> ask user rather than guessing
        if len(profiles) > 1:
            available_labels = ", ".join(
                f"{p.display_name} ({p.directory})" for p in profiles
            )
            return ProfileResolution(
                resolved=False,
                needs_selection=True,
                available_profiles=profiles,
                message=f"Multiple Chrome profiles found: {available_labels}. Please specify which profile to use.",
            )

        # 6. No Chrome profile metadata found (Chrome not installed or not initialized)
        return ProfileResolution(
            resolved=True,
            profile=None,
            available_profiles=[],
            message="Using default browser session.",
        )

    def open_in_profile(
        self,
        *,
        url: Optional[str] = None,
        profile_name: Optional[str] = None,
        website_domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Launch Chrome using a specific profile directory without modifying profile data."""
        resolution = self.resolve_profile(profile_name, website_domain=website_domain)
        if resolution.needs_selection:
            return {
                "success": False,
                "needs_selection": True,
                "message": resolution.message,
                "available_profiles": [
                    {"directory": p.directory, "display_name": p.display_name, "alias": p.alias}
                    for p in resolution.available_profiles
                ],
            }

        exe = self._find_chrome_executable()
        if not exe:
            return {
                "success": False,
                "message": "Google Chrome executable could not be found.",
            }

        args = [exe]
        if resolution.profile is not None:
            args.append(f"--profile-directory={resolution.profile.directory}")
        if url:
            args.append(url)

        subprocess.Popen(args, shell=False)
        profile_label = (
            f" ({resolution.profile.display_name})" if resolution.profile else ""
        )
        msg = (
            f"Opened {url} in Chrome{profile_label}."
            if url
            else f"Opened Chrome{profile_label}."
        )
        return {
            "success": True,
            "message": msg,
            "url": url or "",
            "profile_directory": resolution.profile.directory if resolution.profile else "",
            "profile_name": resolution.profile.display_name if resolution.profile else "",
        }

    @staticmethod
    def _find_chrome_executable() -> Optional[str]:
        for candidate in _CHROME_EXECUTABLES:
            p = Path(candidate)
            if p.is_absolute() and p.exists():
                return str(p)
            found = shutil.which(candidate)
            if found:
                return found
        return None

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            default = {
                "default_profile": "",
                "aliases": {},
                "website_mappings": {},
            }
            self._save_config(default)
            return default
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {"default_profile": "", "aliases": {}, "website_mappings": {}}

    def _save_config(self, payload: Dict[str, Any]) -> None:
        self.config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
