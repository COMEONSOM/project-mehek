# services/automation/execution_verifier.py
"""
Execution Verification, Window Inspection, and Task Lifecycle Ledger.

Provides real OS-level verification for launched processes and visible windows
on Windows, plus an ExecutionLedger so Oblique AI can accurately answer
follow-ups like "Where did you launch it?", "It did not open", and
"Maximize it" without guessing or inventing success.
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_SW_RESTORE = 9
_SW_MAXIMIZE = 3


class TaskState(str, Enum):
    REQUESTED = "REQUESTED"
    UNDERSTOOD = "UNDERSTOOD"
    PLANNED = "PLANNED"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class WindowInfo:
    hwnd: int
    pid: int
    title: str
    visible: bool


@dataclass
class LaunchRecord:
    action_name: str
    app_name: str
    target: str
    pid: Optional[int] = None
    window_title: Optional[str] = None
    window_visible: bool = False
    process_running: bool = False
    verified: bool = False
    launched_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_pid_running(pid: Optional[int]) -> bool:
    """Check whether a Windows process ID is currently active."""
    if not pid or pid <= 0:
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == _STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


def enum_visible_windows() -> List[WindowInfo]:
    """Enumerate visible top-level Windows with non-empty titles."""
    windows: List[WindowInfo] = []
    try:
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _callback(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            pid = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            windows.append(
                WindowInfo(
                    hwnd=int(hwnd),
                    pid=int(pid.value),
                    title=title,
                    visible=True,
                )
            )
            return True

        user32.EnumWindows(WNDENUMPROC(_callback), 0)
    except Exception:
        pass
    return windows


def find_windows(
    *,
    pid: Optional[int] = None,
    title_hint: Optional[str] = None,
) -> List[WindowInfo]:
    """Find visible windows matching a PID and/or title substring."""
    all_wins = enum_visible_windows()
    hits: List[WindowInfo] = []
    hint = (title_hint or "").strip().lower()
    for w in all_wins:
        if pid is not None and w.pid == pid:
            hits.append(w)
        elif hint and hint in w.title.lower():
            hits.append(w)
    return hits


def maximize_window(
    *,
    pid: Optional[int] = None,
    title_hint: Optional[str] = None,
) -> Dict[str, Any]:
    """Maximize and bring to foreground a matching visible window."""
    hits = find_windows(pid=pid, title_hint=title_hint)
    if not hits and pid is not None and title_hint:
        # Fallback to title_hint if launcher PID spawned a child process (e.g. wt/chrome).
        hits = find_windows(title_hint=title_hint)
    if not hits:
        return {
            "success": False,
            "message": f"No visible window found for {title_hint or f'PID {pid}'}.",
        }
    target = hits[0]
    try:
        user32 = ctypes.windll.user32
        user32.ShowWindow(target.hwnd, _SW_RESTORE)
        user32.ShowWindow(target.hwnd, _SW_MAXIMIZE)
        user32.SetForegroundWindow(target.hwnd)
        return {
            "success": True,
            "message": f"Maximized '{target.title}'.",
            "window": asdict(target),
        }
    except Exception as exc:
        return {"success": False, "message": f"Failed to maximize window: {exc}"}


def verify_launch(
    app_name: str,
    target: str,
    *,
    pid: Optional[int] = None,
    action_name: str = "launch_application",
    timeout_s: float = 1.2,
    poll_interval_s: float = 0.2,
) -> LaunchRecord:
    """Verify whether a launched application process and/or window is active."""
    deadline = time.monotonic() + max(0.1, timeout_s)
    proc_alive = is_pid_running(pid) if pid else False
    wins: List[WindowInfo] = []

    while time.monotonic() < deadline:
        if pid:
            proc_alive = is_pid_running(pid)
            wins = find_windows(pid=pid, title_hint=app_name)
        else:
            wins = find_windows(title_hint=app_name)
        if wins or (pid and proc_alive and time.monotonic() + poll_interval_s >= deadline):
            break
        time.sleep(poll_interval_s)

    if not wins:
        wins = find_windows(pid=pid, title_hint=app_name)

    win_title = wins[0].title if wins else None
    win_visible = bool(wins)
    verified = bool(proc_alive or win_visible)

    if verified:
        parts = [f"{app_name} launched"]
        if pid:
            parts.append(f"PID {pid}")
        if win_title:
            parts.append(f"window '{win_title}'")
        msg = " (" + ", ".join(parts[1:]) + ")." if len(parts) > 1 else "."
        message = f"{parts[0]}{msg}"
    else:
        message = f"Could not verify that {app_name} opened (target: {target})."

    return LaunchRecord(
        action_name=action_name,
        app_name=app_name,
        target=target,
        pid=pid,
        window_title=win_title,
        window_visible=win_visible,
        process_running=proc_alive,
        verified=verified,
        launched_at=_now_iso(),
        message=message,
    )


class ExecutionLedger:
    """Tracks recent task and launch records for inspection and recovery."""

    def __init__(self, max_entries: int = 50) -> None:
        self.max_entries = max_entries
        self.launch_history: List[LaunchRecord] = []
        self.task_history: List[Dict[str, Any]] = []

    def record_launch(self, record: LaunchRecord) -> None:
        self.launch_history.append(record)
        if len(self.launch_history) > self.max_entries:
            self.launch_history = self.launch_history[-self.max_entries :]

    def record_task(
        self,
        *,
        command: str,
        action: str,
        state: TaskState,
        provider: str,
        success: bool,
        message: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.task_history.append(
            {
                "command": command,
                "action": action,
                "state": state.value,
                "provider": provider,
                "success": success,
                "message": message,
                "metadata": metadata or {},
                "timestamp": _now_iso(),
            }
        )
        if len(self.task_history) > self.max_entries:
            self.task_history = self.task_history[-self.max_entries :]

    @property
    def last_launch(self) -> Optional[LaunchRecord]:
        return self.launch_history[-1] if self.launch_history else None

    @property
    def last_task(self) -> Optional[Dict[str, Any]]:
        return self.task_history[-1] if self.task_history else None


_default_ledger: Optional[ExecutionLedger] = None


def get_execution_ledger() -> ExecutionLedger:
    global _default_ledger
    if _default_ledger is None:
        _default_ledger = ExecutionLedger()
    return _default_ledger
