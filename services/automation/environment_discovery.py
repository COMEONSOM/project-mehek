# services/automation/environment_discovery.py
"""
Environment-Aware Windows Capability Discovery & Verified System Controls.

Discovers OS metadata, Windows Known Folders, supported ms-settings: URIs,
wallpaper image candidates (targeted image folders only — never full-drive
scans), native file picker fallback, and verified wallpaper/brightness actions.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs.settings import settings

_SPI_GETDESKWALLPAPER = 0x0073
_SPI_SETDESKWALLPAPER = 0x0014
_SPIF_UPDATEINIFILE = 0x01
_SPIF_SENDCHANGE = 0x02

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})


@dataclass(frozen=True)
class SettingsDestination:
    key: str
    title: str
    uri: str
    aliases: List[str] = field(default_factory=list)
    guidance: str = ""


WINDOWS_SETTINGS_CATALOG: Dict[str, SettingsDestination] = {
    "windows_settings": SettingsDestination(
        key="windows_settings",
        title="Windows Settings",
        uri="ms-settings:",
        aliases=["settings", "windows settings", "system settings"],
        guidance="Windows Settings is open.",
    ),
    "personalization_background": SettingsDestination(
        key="personalization_background",
        title="Personalization → Background",
        uri="ms-settings:personalization-background",
        aliases=[
            "wallpaper settings",
            "background settings",
            "personalization",
            "personalization background",
            "desktop background settings",
        ],
        guidance="Windows Personalization → Background is open. Choose an image under 'Personalize your background'.",
    ),
    "display": SettingsDestination(
        key="display",
        title="System → Display",
        uri="ms-settings:display",
        aliases=["display settings", "screen resolution", "display resolution", "monitor settings", "display"],
        guidance="Display Settings is open. You can adjust resolution, scale, and orientation there.",
    ),
    "bluetooth": SettingsDestination(
        key="bluetooth",
        title="Bluetooth & Devices",
        uri="ms-settings:bluetooth",
        aliases=["bluetooth", "bluetooth settings", "pair bluetooth", "connect bluetooth"],
        guidance="Bluetooth & Devices settings opened. Toggle Bluetooth or select 'Add device'.",
    ),
    "wifi_network": SettingsDestination(
        key="wifi_network",
        title="Network & Internet → Wi-Fi",
        uri="ms-settings:network-wifi",
        aliases=["wifi", "wi-fi", "wifi settings", "network settings", "internet settings", "network"],
        guidance="Network & Wi-Fi settings opened. Select your wireless network to connect.",
    ),
    "sound": SettingsDestination(
        key="sound",
        title="System → Sound",
        uri="ms-settings:sound",
        aliases=["sound", "sound settings", "audio settings", "speaker settings", "microphone settings"],
        guidance="Sound settings opened. Adjust output/input devices and volume levels there.",
    ),
    "default_apps": SettingsDestination(
        key="default_apps",
        title="Apps → Default Apps",
        uri="ms-settings:defaultapps",
        aliases=["default apps", "default browser", "default applications"],
        guidance="Default Apps settings opened.",
    ),
    "installed_apps": SettingsDestination(
        key="installed_apps",
        title="Apps → Installed Apps",
        uri="ms-settings:appsfeatures",
        aliases=["installed apps", "apps and features", "uninstall apps", "remove applications"],
        guidance="Installed Apps settings opened.",
    ),
    "power_battery": SettingsDestination(
        key="power_battery",
        title="System → Power & Battery",
        uri="ms-settings:powersleep",
        aliases=["power settings", "battery settings", "power mode", "sleep settings"],
        guidance="Power & Battery settings opened.",
    ),
    "time_language": SettingsDestination(
        key="time_language",
        title="Time & Language",
        uri="ms-settings:regionlanguage",
        aliases=["language settings", "time and language", "region settings"],
        guidance="Time & Language settings opened.",
    ),
    "accessibility": SettingsDestination(
        key="accessibility",
        title="Accessibility",
        uri="ms-settings:easeofaccess",
        aliases=["accessibility", "accessibility settings", "ease of access"],
        guidance="Accessibility settings opened.",
    ),
    "windows_update": SettingsDestination(
        key="windows_update",
        title="Windows Update",
        uri="ms-settings:windowsupdate",
        aliases=["windows update", "update windows", "system update"],
        guidance="Windows Update settings opened.",
    ),
    "storage": SettingsDestination(
        key="storage",
        title="System → Storage",
        uri="ms-settings:storagesense",
        aliases=["storage settings", "disk space settings", "storage"],
        guidance="Storage settings opened.",
    ),
    "printers": SettingsDestination(
        key="printers",
        title="Bluetooth & Devices → Printers & Scanners",
        uri="ms-settings:printers",
        aliases=["printer settings", "printers", "scanners"],
        guidance="Printers & Scanners settings opened.",
    ),
}


@dataclass
class WallpaperCandidate:
    index: int
    filename: str
    full_path: str
    source_folder: str
    size_bytes: int
    modified_iso: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EnvironmentDiscoveryService:
    """Discovers Windows known folders, settings URIs, and targeted media/capabilities."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = cache_path or (
            settings.personalization_dir / "environment_catalog.json"
        )

    def get_known_folders(self) -> Dict[str, str]:
        home = Path.home()
        folders: Dict[str, Path] = {
            "home": home,
            "desktop": home / "Desktop",
            "documents": home / "Documents",
            "downloads": home / "Downloads",
            "pictures": home / "Pictures",
            "videos": home / "Videos",
            "music": home / "Music",
        }
        onedrive = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
        if onedrive:
            od_path = Path(onedrive)
            if od_path.exists():
                folders["onedrive"] = od_path
                if (od_path / "Pictures").exists():
                    folders["onedrive_pictures"] = od_path / "Pictures"
                if (od_path / "Desktop").exists():
                    folders["onedrive_desktop"] = od_path / "Desktop"
        win_wall = Path(r"C:\Windows\Web\Wallpaper")
        if win_wall.exists():
            folders["windows_wallpaper"] = win_wall

        return {k: str(v) for k, v in folders.items() if v.exists()}

    def build_capability_summary(self, *, save: bool = True) -> Dict[str, Any]:
        summary = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "os": {
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
                "machine": platform.machine(),
            },
            "known_folders": self.get_known_folders(),
            "settings_destinations": [
                {"key": d.key, "title": d.title, "uri": d.uri}
                for d in WINDOWS_SETTINGS_CATALOG.values()
            ],
            "current_wallpaper": self.get_current_wallpaper(),
        }
        if save:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception:
                pass
        return summary

    def resolve_settings_destination(self, query: str) -> Optional[SettingsDestination]:
        q = " ".join((query or "").strip().lower().split())
        if not q:
            return None
        if q in WINDOWS_SETTINGS_CATALOG:
            return WINDOWS_SETTINGS_CATALOG[q]
        for dest in WINDOWS_SETTINGS_CATALOG.values():
            if q == dest.title.lower() or q in dest.aliases:
                return dest
        for dest in WINDOWS_SETTINGS_CATALOG.values():
            if any(alias in q or q in alias for alias in dest.aliases):
                return dest
        return None

    def open_settings_page(self, target: str) -> Dict[str, Any]:
        dest = self.resolve_settings_destination(target)
        if dest is None:
            return {
                "success": False,
                "state": "SETTING_VERIFICATION_FAILED",
                "message": f"No Windows Settings destination matched '{target}'.",
            }
        try:
            os.startfile(dest.uri)  # type: ignore[attr-defined]
            return {
                "success": True,
                "state": "SETTINGS_OPENED",
                "destination_key": dest.key,
                "title": dest.title,
                "uri": dest.uri,
                "message": f"Opened {dest.title}. {dest.guidance}".strip(),
            }
        except Exception as exc:
            return {
                "success": False,
                "state": "SETTING_VERIFICATION_FAILED",
                "message": f"Failed to open {dest.title}: {exc}",
            }

    def discover_wallpaper_images(
        self,
        *,
        search_dirs: Optional[List[Path]] = None,
        limit: int = 20,
    ) -> List[WallpaperCandidate]:
        """Search targeted image folders (never Documents/full drive) for wallpapers."""
        if search_dirs is not None:
            roots = [(d.name or str(d), d) for d in search_dirs if d.exists() and d.is_dir()]
        else:
            kf = self.get_known_folders()
            ordered_keys = [
                "pictures",
                "onedrive_pictures",
                "desktop",
                "downloads",
                "windows_wallpaper",
            ]
            roots = [(k, Path(kf[k])) for k in ordered_keys if k in kf]

        found: List[tuple[float, str, Path]] = []
        seen_paths: set[str] = set()
        max_visited_per_root = 400

        for label, root in roots:
            visited = 0
            try:
                for item in root.rglob("*"):
                    visited += 1
                    if visited > max_visited_per_root:
                        break
                    if not item.is_file():
                        continue
                    if item.suffix.lower() not in _IMAGE_EXTENSIONS:
                        continue
                    resolved = str(item.resolve())
                    if resolved in seen_paths:
                        continue
                    seen_paths.add(resolved)
                    try:
                        mtime = item.stat().st_mtime
                        found.append((mtime, label, item))
                    except OSError:
                        continue
            except Exception:
                continue

        # Sort newest first (user Pictures/Downloads appear promptly), limit results
        found.sort(key=lambda x: x[0], reverse=True)
        candidates: List[WallpaperCandidate] = []
        for idx, (mtime, label, path_obj) in enumerate(found[: max(1, limit)], start=1):
            try:
                size = path_obj.stat().st_size
            except OSError:
                size = 0
            candidates.append(
                WallpaperCandidate(
                    index=idx,
                    filename=path_obj.name,
                    full_path=str(path_obj.resolve()),
                    source_folder=label,
                    size_bytes=size,
                    modified_iso=datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                )
            )
        return candidates

    def open_native_image_picker(self, initial_dir: Optional[str] = None) -> Dict[str, Any]:
        """Open a native Windows file picker dialog for image selection."""
        start_dir = initial_dir or self.get_known_folders().get("pictures") or str(Path.home())
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askopenfilename(
                parent=root,
                initialdir=start_dir,
                title="Select Wallpaper Image — Only Mehek",
                filetypes=[
                    ("Image files", "*.jpg *.jpeg *.png *.webp *.bmp"),
                    ("All files", "*.*"),
                ],
            )
            root.destroy()
            if not selected:
                return {"success": False, "cancelled": True, "message": "Image selection was cancelled."}
            return {"success": True, "path": selected, "message": f"Selected image: {Path(selected).name}."}
        except Exception as exc:
            return {"success": False, "cancelled": False, "message": f"Could not open image picker: {exc}"}

    @staticmethod
    def get_current_wallpaper() -> str:
        """Read the active Windows desktop wallpaper path via SystemParametersInfoW."""
        try:
            buf = ctypes.create_unicode_buffer(512)
            ok = ctypes.windll.user32.SystemParametersInfoW(
                _SPI_GETDESKWALLPAPER, len(buf), buf, 0
            )
            return buf.value.strip() if ok else ""
        except Exception:
            return ""

    def set_wallpaper_verified(self, image_path: str) -> Dict[str, Any]:
        """Apply desktop wallpaper and verify via SPI_GETDESKWALLPAPER."""
        target = Path((image_path or "").strip())
        if not target.exists() or not target.is_file():
            return {"success": False, "verified": False, "message": f"Image file not found: {image_path}"}
        if target.suffix.lower() not in _IMAGE_EXTENSIONS:
            return {
                "success": False,
                "verified": False,
                "message": f"Unsupported image format '{target.suffix}'. Use JPG, PNG, WEBP, or BMP.",
            }
        resolved = str(target.resolve())
        try:
            ok = ctypes.windll.user32.SystemParametersInfoW(
                _SPI_SETDESKWALLPAPER,
                0,
                resolved,
                _SPIF_UPDATEINIFILE | _SPIF_SENDCHANGE,
            )
            if not ok:
                return {"success": False, "verified": False, "message": "Windows rejected the wallpaper update."}
            actual = self.get_current_wallpaper()
            verified = bool(actual) and (
                Path(actual).resolve() == target.resolve() or target.name.lower() in actual.lower()
            )
            return {
                "success": True,
                "verified": verified,
                "path": resolved,
                "verified_wallpaper": actual,
                "message": (
                    f"Desktop wallpaper updated and verified ({target.name})."
                    if verified
                    else f"Wallpaper applied ({target.name}), though Windows reported '{actual}'."
                ),
            }
        except Exception as exc:
            return {"success": False, "verified": False, "message": f"Failed to set wallpaper: {exc}"}

    @staticmethod
    def adjust_brightness(level: Optional[int] = None, delta: int = 0) -> Dict[str, Any]:
        """Adjust laptop/internal display brightness via WMI; report honestly if unsupported."""
        ps = (
            "$b = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction SilentlyContinue; "
            "$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction SilentlyContinue; "
            "if (-not $b -or -not $m) { Write-Output 'UNSUPPORTED'; exit 0 }; "
            "$cur = [int]$b.CurrentBrightness; "
            + (f"$target = {max(0, min(100, int(level)))}; " if level is not None else f"$target = [Math]::Max(0, [Math]::Min(100, $cur + ({int(delta)}))); ")
            + "$m.WmiSetBrightness(1, $target) | Out-Null; "
            "Write-Output $target"
        )
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=6,
                creationflags=creationflags,
                shell=False,
            )
            out = (res.stdout or "").strip()
            if out == "UNSUPPORTED" or not out:
                return {
                    "success": False,
                    "supported": False,
                    "message": "This display does not expose software WMI brightness control. Opening Display Settings instead.",
                }
            return {
                "success": True,
                "supported": True,
                "brightness": int(out),
                "message": f"Display brightness set to {out}%.",
            }
        except Exception as exc:
            return {"success": False, "supported": False, "message": f"Brightness adjustment failed: {exc}"}


_default_env_discovery: Optional[EnvironmentDiscoveryService] = None


def get_environment_discovery() -> EnvironmentDiscoveryService:
    global _default_env_discovery
    if _default_env_discovery is None:
        _default_env_discovery = EnvironmentDiscoveryService()
    return _default_env_discovery
