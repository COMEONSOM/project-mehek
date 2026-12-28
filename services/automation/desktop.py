# services/automation/desktop.py
"""
Deterministic, safe desktop & file system action handlers.

All functions here are ordinary deterministic OS/browser operations.
They never execute arbitrary AI-generated shell commands.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.vision.screenshot import ScreenshotService

# Allowlisted application aliases -> safe executable or URI/command
_APP_ALIASES: Dict[str, List[str]] = {
    "chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
    "google chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
    "edge": ["msedge.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"],
    "microsoft edge": ["msedge.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"],
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "vscode": ["code.cmd", "code.exe", "Code.exe"],
    "vs code": ["code.cmd", "code.exe", "Code.exe"],
    "visual studio code": ["code.cmd", "code.exe", "Code.exe"],
    "code": ["code.cmd", "code.exe", "Code.exe"],
    "paint": ["mspaint.exe"],
    "task manager": ["taskmgr.exe"],
    "control panel": ["control.exe"],
    "snipping tool": ["snippingtool.exe"],
    "settings": ["ms-settings:"],
    "windows settings": ["ms-settings:"],
    "terminal": ["wt.exe"],
    "windows terminal": ["wt.exe"],
    "powershell": ["powershell.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "spotify": ["spotify.exe"],
}

_KNOWN_FOLDERS: Dict[str, Path] = {
    "home": Path.home(),
    "desktop": Path.home() / "Desktop",
    "documents": Path.home() / "Documents",
    "downloads": Path.home() / "Downloads",
    "pictures": Path.home() / "Pictures",
    "music": Path.home() / "Music",
    "videos": Path.home() / "Videos",
}


def _find_executable(candidates: List[str]) -> Optional[str]:
    for candidate in candidates:
        if candidate.endswith(":"):
            return candidate
        p = Path(candidate)
        if p.is_absolute() and p.exists():
            return str(p)
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _resolve_folder(folder_spec: str) -> Path:
    raw = (folder_spec or "").strip()
    if not raw:
        return Path.home()
    alias = _KNOWN_FOLDERS.get(raw.lower())
    if alias is not None:
        return alias
    return Path(raw).expanduser().resolve()


def open_chrome(url: Optional[str] = None) -> Dict[str, Any]:
    """Open Google Chrome, optionally navigating to a validated URL."""
    target_url = _normalize_web_url(url) if url else None
    exe = _find_executable(_APP_ALIASES["chrome"])

    if exe:
        args = [exe]
        if target_url:
            args.append(target_url)
        subprocess.Popen(args, shell=False)
        msg = f"Opened Chrome at {target_url}." if target_url else "Opened Chrome."
        return {"success": True, "message": msg, "url": target_url or "", "executable": exe}

    if target_url:
        webbrowser.open(target_url)
        return {
            "success": True,
            "message": f"Chrome executable not found; opened {target_url} in default browser.",
            "url": target_url,
        }

    return {
        "success": False,
        "message": "Google Chrome is not installed or could not be found in PATH.",
    }


def search_google(query: str) -> Dict[str, Any]:
    """Search Google for the given query in the browser."""
    cleaned = (query or "").strip()
    if not cleaned:
        return {"success": False, "message": "Search query cannot be empty."}

    encoded = urllib.parse.quote_plus(cleaned)
    search_url = f"https://www.google.com/search?q={encoded}"
    res = open_chrome(search_url)
    if res.get("success"):
        res["message"] = f"Searched Google for '{cleaned}'."
        res["query"] = cleaned
    return res


def open_website(url: str) -> Dict[str, Any]:
    """Open a website URL in the browser."""
    normalized = _normalize_web_url(url)
    if not normalized:
        return {"success": False, "message": f"Invalid website URL: {url!r}"}

    webbrowser.open(normalized)
    return {
        "success": True,
        "message": f"Opened {normalized}.",
        "url": normalized,
    }


def _launch_target_process(target: str) -> Optional[int]:
    """Launch an executable, URI, or .lnk shortcut and return its PID if available."""
    if target.endswith(":"):
        os.startfile(target)  # type: ignore[attr-defined]
        return None
    if target.lower().endswith(".lnk"):
        os.startfile(target)  # type: ignore[attr-defined]
        return None

    exe_name = Path(target).name.lower()
    creationflags = 0
    if os.name == "nt" and exe_name in {"powershell.exe", "pwsh.exe", "cmd.exe"}:
        creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)
    proc = subprocess.Popen([target], shell=False, creationflags=creationflags)
    return getattr(proc, "pid", None)


def launch_application(app_name: str) -> Dict[str, Any]:
    """Launch an installed application via allowlist, Start Menu, or dynamic discovery."""
    from services.automation.app_discovery import get_app_discovery
    from services.automation.execution_verifier import get_execution_ledger, verify_launch

    raw = (app_name or "").strip()
    if not raw:
        return {"success": False, "message": "Application name cannot be empty."}

    key = raw.lower()
    resolved_name = raw
    target: Optional[str] = None

    candidates = _APP_ALIASES.get(key)
    if candidates:
        target = _find_executable(candidates)

    if not target:
        shortcut = _find_start_menu_shortcut(key)
        if shortcut is not None:
            resolved_name = shortcut.stem
            target = str(shortcut)

    if not target:
        discovered = get_app_discovery().resolve_or_discover(raw)
        if discovered is not None:
            resolved_name = discovered.display_name
            target = discovered.launch_target

    if not target:
        return {
            "success": False,
            "message": f"Application '{raw}' was not found in the safe launcher list or Application Catalog.",
        }

    try:
        pid = _launch_target_process(target)
    except Exception as exc:
        return {
            "success": False,
            "message": f"Failed to launch {resolved_name} ({target}): {exc}",
            "application": resolved_name,
            "target": target,
        }

    record = verify_launch(
        resolved_name,
        target,
        pid=pid,
        action_name="launch_application",
        timeout_s=0.8 if pid else 0.5,
    )
    get_execution_ledger().record_launch(record)

    return {
        "success": True if (pid or record.verified or target.endswith(":") or target.lower().endswith(".lnk")) else False,
        "message": record.message if record.verified else f"Launched {resolved_name} ({target}).",
        "application": resolved_name,
        "target": target,
        "pid": record.pid,
        "window_title": record.window_title,
        "window_visible": record.window_visible,
        "verified": record.verified,
    }


def open_folder(folder: str) -> Dict[str, Any]:
    """Open a folder in File Explorer."""
    target = _resolve_folder(folder)
    if not target.exists() or not target.is_dir():
        return {"success": False, "message": f"Folder does not exist: {target}"}

    os.startfile(str(target))  # type: ignore[attr-defined]
    return {"success": True, "message": f"Opened folder {target}.", "path": str(target)}


def find_local_document(
    query: str,
    folder: Optional[str] = None,
    max_results: int = 10,
) -> Dict[str, Any]:
    """Find local documents matching a filename substring in common user folders."""
    needle = (query or "").strip().lower()
    if not needle:
        return {"success": False, "message": "Document search query cannot be empty.", "matches": []}

    search_roots = (
        [_resolve_folder(folder)]
        if folder
        else [
            _KNOWN_FOLDERS["documents"],
            _KNOWN_FOLDERS["desktop"],
            _KNOWN_FOLDERS["downloads"],
        ]
    )

    matches: List[str] = []
    max_results = max(1, min(int(max_results), 25))
    max_visited = 5000
    visited = 0

    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            # Skip hidden/system/venv directories for speed
            dirnames[:] = [
                d
                for d in dirnames
                if not d.startswith(".") and d.lower() not in {"node_modules", "__pycache__", ".venv", "venv"}
            ]
            for fname in filenames:
                visited += 1
                if needle in fname.lower():
                    matches.append(str(Path(dirpath) / fname))
                    if len(matches) >= max_results:
                        return {
                            "success": True,
                            "message": f"Found {len(matches)} matching file(s).",
                            "matches": matches,
                        }
                if visited >= max_visited:
                    break
            if visited >= max_visited:
                break

    if not matches:
        return {
            "success": True,
            "message": f"No documents matching '{query}' were found.",
            "matches": [],
        }
    return {
        "success": True,
        "message": f"Found {len(matches)} matching file(s).",
        "matches": matches,
    }


def take_screenshot(filename: Optional[str] = None) -> Dict[str, Any]:
    """Capture a full-screen screenshot using ScreenshotService."""
    service = ScreenshotService()
    output_path = service.capture_fullscreen(filename=filename)
    return {
        "success": True,
        "message": f"Screenshot saved to {output_path}.",
        "path": str(output_path),
    }


def list_files(folder: str = "desktop", limit: int = 30) -> Dict[str, Any]:
    """List files and folders inside a directory."""
    target = _resolve_folder(folder)
    if not target.exists() or not target.is_dir():
        return {"success": False, "message": f"Directory not found: {target}", "entries": []}

    limit = max(1, min(int(limit), 100))
    entries = []
    for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:limit]:
        entries.append(
            {
                "name": item.name,
                "type": "dir" if item.is_dir() else "file",
                "path": str(item),
            }
        )
    return {
        "success": True,
        "message": f"Listed {len(entries)} item(s) in {target}.",
        "path": str(target),
        "entries": entries,
    }


def read_file_text(file_path: str, max_chars: int = 4000) -> Dict[str, Any]:
    """Read text content from a local file (bounded for safety)."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        return {"success": False, "message": f"File not found: {path}"}

    max_chars = max(100, min(int(max_chars), 20000))
    try:
        content = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        return {
            "success": True,
            "message": f"Read {len(content)} characters from {path.name}.",
            "path": str(path),
            "content": content,
        }
    except Exception as exc:
        return {"success": False, "message": f"Could not read file: {exc}"}


def create_or_update_file(file_path: str, content: str) -> Dict[str, Any]:
    """Write text content to a file (requires user confirmation before execution)."""
    path = Path(file_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {
        "success": True,
        "message": f"Saved file {path}.",
        "path": str(path),
    }


def delete_file(file_path: str) -> Dict[str, Any]:
    """Delete a local file (requires user confirmation before execution)."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return {"success": False, "message": f"File not found: {path}"}
    if path.is_dir():
        return {"success": False, "message": f"Refusing to delete directory via delete_file: {path}"}
    path.unlink()
    return {"success": True, "message": f"Deleted file {path}.", "path": str(path)}


# ------------------------------------------------------------------ #
# Internal helpers                                                   #
# ------------------------------------------------------------------ #


def _normalize_web_url(url: Optional[str]) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    if " " in raw:
        return ""
    if not raw.startswith(("http://", "https://")):
        raw = f"https://{raw}"
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return raw


def _find_start_menu_shortcut(app_key: str) -> Optional[Path]:
    roots = [
        Path(os.environ.get("ProgramData", r"C:\ProgramData"))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs",
        Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    partial_match: Optional[Path] = None
    for root in roots:
        if not root.exists():
            continue
        for shortcut in root.rglob("*.lnk"):
            stem = shortcut.stem.lower()
            if stem == app_key:
                return shortcut
            if app_key in stem and partial_match is None:
                partial_match = shortcut
    return partial_match
