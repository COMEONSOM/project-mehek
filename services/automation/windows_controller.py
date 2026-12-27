# services/automation/windows_controller.py
"""
Deterministic Windows Operating System Control & System Information.

Provides safe, validated application launching, read-only system diagnostics,
audio/brightness/wallpaper controls, and workstation locking with confirmation
gates for disruptive actions.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

_VK_VOLUME_MUTE = 0xAD
_VK_VOLUME_DOWN = 0xAE
_VK_VOLUME_UP = 0xAF
_KEYEVENTF_KEYUP = 0x0002
_SPI_SETDESKWALLPAPER = 0x0014
_SPIF_UPDATEINIFILE = 0x01
_SPIF_SENDCHANGE = 0x02


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


class WindowsController:
    """Safe, deterministic Windows system info & control wrapper."""

    # ------------------------------------------------------------------ #
    # System Information (Read-Only)                                     #
    # ------------------------------------------------------------------ #

    def get_datetime(self) -> Dict[str, Any]:
        now = datetime.now()
        formatted = now.strftime("%A, %B %d, %Y at %I:%M %p")
        return {
            "success": True,
            "message": f"Current date and time: {formatted}.",
            "iso": now.isoformat(),
            "formatted": formatted,
        }

    def get_battery_status(self) -> Dict[str, Any]:
        try:
            status = _SYSTEM_POWER_STATUS()
            ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
            if not ok:
                return {"success": False, "message": "Unable to read battery status."}
            pct = int(status.BatteryLifePercent)
            plugged = status.ACLineStatus == 1
            if pct == 255:
                return {
                    "success": True,
                    "message": "No battery detected (running on AC power).",
                    "plugged_in": plugged,
                    "percent": None,
                }
            state = "charging / plugged in" if plugged else "on battery"
            return {
                "success": True,
                "message": f"Battery is at {pct}% ({state}).",
                "percent": pct,
                "plugged_in": plugged,
            }
        except Exception as exc:
            return {"success": False, "message": f"Battery check failed: {exc}"}

    def get_ram_usage(self) -> Dict[str, Any]:
        try:
            mem = _MEMORYSTATUSEX()
            mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
            total_gb = round(mem.ullTotalPhys / (1024 ** 3), 2)
            avail_gb = round(mem.ullAvailPhys / (1024 ** 3), 2)
            used_gb = round(total_gb - avail_gb, 2)
            return {
                "success": True,
                "message": f"RAM usage: {mem.dwMemoryLoad}% ({used_gb} GB used of {total_gb} GB).",
                "memory_load_percent": int(mem.dwMemoryLoad),
                "total_gb": total_gb,
                "available_gb": avail_gb,
                "used_gb": used_gb,
            }
        except Exception as exc:
            return {"success": False, "message": f"RAM check failed: {exc}"}

    def get_cpu_info(self) -> Dict[str, Any]:
        cores = os.cpu_count() or 0
        proc = platform.processor() or platform.machine()
        return {
            "success": True,
            "message": f"CPU: {proc} with {cores} logical cores.",
            "processor": proc,
            "logical_cores": cores,
            "architecture": platform.machine(),
        }

    def get_disk_space(self, drive: str = "C:\\") -> Dict[str, Any]:
        try:
            usage = shutil.disk_usage(drive)
            total_gb = round(usage.total / (1024 ** 3), 2)
            free_gb = round(usage.free / (1024 ** 3), 2)
            used_gb = round(usage.used / (1024 ** 3), 2)
            return {
                "success": True,
                "message": f"Drive {drive} has {free_gb} GB free of {total_gb} GB.",
                "drive": drive,
                "total_gb": total_gb,
                "used_gb": used_gb,
                "free_gb": free_gb,
            }
        except Exception as exc:
            return {"success": False, "message": f"Disk check failed: {exc}"}

    def check_network_connectivity(self) -> Dict[str, Any]:
        try:
            with socket.create_connection(("8.8.8.8", 53), timeout=3):
                pass
            return {
                "success": True,
                "connected": True,
                "message": "Network connectivity is active.",
            }
        except OSError:
            return {
                "success": True,
                "connected": False,
                "message": "No active internet connectivity detected.",
            }

    def list_running_applications(self, limit: int = 20) -> Dict[str, Any]:
        try:
            proc = subprocess.run(
                ["tasklist", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
                shell=False,
            )
            names: List[str] = []
            seen: set[str] = set()
            for line in proc.stdout.splitlines():
                parts = [p.strip('"') for p in line.split('","')]
                if parts and parts[0]:
                    name = parts[0]
                    if name.lower() not in seen:
                        seen.add(name.lower())
                        names.append(name)
                if len(names) >= max(1, min(limit, 50)):
                    break
            return {
                "success": True,
                "message": f"Found {len(names)} running application processes.",
                "processes": names,
            }
        except Exception as exc:
            return {"success": False, "message": f"Could not list running applications: {exc}"}

    def list_installed_applications(self, limit: int = 30) -> Dict[str, Any]:
        roots = [
            Path(os.environ.get("ProgramData", r"C:\ProgramData"))
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs",
            Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        apps: List[str] = []
        seen: set[str] = set()
        for root in roots:
            if not root.exists():
                continue
            for lnk in root.rglob("*.lnk"):
                stem = lnk.stem.strip()
                if stem and stem.lower() not in seen:
                    seen.add(stem.lower())
                    apps.append(stem)
                if len(apps) >= max(1, min(limit, 100)):
                    break
        return {
            "success": True,
            "message": f"Found {len(apps)} installed Start Menu applications.",
            "applications": sorted(apps),
        }

    # ------------------------------------------------------------------ #
    # System Control                                                     #
    # ------------------------------------------------------------------ #

    def adjust_volume(self, action: str, steps: int = 3) -> Dict[str, Any]:
        """Adjust system volume using Windows virtual media keys (up/down/mute)."""
        act = (action or "").strip().lower()
        steps = max(1, min(int(steps), 15))
        if act in {"mute", "unmute", "toggle_mute"}:
            self._press_vk(_VK_VOLUME_MUTE)
            return {"success": True, "message": "Toggled system audio mute."}
        if act in {"up", "increase"}:
            for _ in range(steps):
                self._press_vk(_VK_VOLUME_UP)
            return {"success": True, "message": f"Increased system volume ({steps} steps)."}
        if act in {"down", "decrease"}:
            for _ in range(steps):
                self._press_vk(_VK_VOLUME_DOWN)
            return {"success": True, "message": f"Decreased system volume ({steps} steps)."}
        return {"success": False, "message": f"Unsupported volume action: {action!r}"}

    def set_brightness(self, level: int) -> Dict[str, Any]:
        """Set display brightness (0-100) via WMI if supported by the display."""
        pct = max(0, min(int(level), 100))
        ps_cmd = (
            f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods)"
            f".WmiSetBrightness(1,{pct})"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=5,
                shell=False,
            )
            if proc.returncode == 0:
                return {"success": True, "message": f"Set screen brightness to {pct}%.", "level": pct}
            return {
                "success": False,
                "message": "Brightness control is not supported on this display.",
            }
        except Exception as exc:
            return {"success": False, "message": f"Brightness control failed: {exc}"}

    def change_wallpaper(self, image_path: str) -> Dict[str, Any]:
        """Change the Windows desktop wallpaper (requires confirmation)."""
        path = Path(image_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            return {"success": False, "message": f"Wallpaper image not found: {path}"}
        ok = ctypes.windll.user32.SystemParametersInfoW(
            _SPI_SETDESKWALLPAPER,
            0,
            str(path),
            _SPIF_UPDATEINIFILE | _SPIF_SENDCHANGE,
        )
        if ok:
            return {"success": True, "message": f"Changed desktop wallpaper to {path.name}.", "path": str(path)}
        return {"success": False, "message": "Windows rejected the wallpaper change."}

    def lock_workstation(self) -> Dict[str, Any]:
        """Lock the Windows workstation (requires confirmation)."""
        ok = ctypes.windll.user32.LockWorkStation()
        if ok:
            return {"success": True, "message": "Workstation locked."}
        return {"success": False, "message": "Failed to lock workstation."}

    @staticmethod
    def _press_vk(vk_code: int) -> None:
        ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk_code, 0, _KEYEVENTF_KEYUP, 0)
