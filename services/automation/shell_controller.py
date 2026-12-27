# services/automation/shell_controller.py
"""
Controlled PowerShell & Diagnostic Command Execution.

Classifies commands into LOW / MEDIUM / HIGH risk levels, blocks automatic
execution of arbitrary or elevated commands, and enforces timeouts and
output-size limits.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class DiagnosticPreset:
    name: str
    args: List[str]
    risk: RiskLevel
    description: str


_DIAGNOSTIC_PRESETS: Dict[str, DiagnosticPreset] = {
    "python_version": DiagnosticPreset(
        name="python_version",
        args=["python", "--version"],
        risk=RiskLevel.LOW,
        description="Check installed Python version.",
    ),
    "node_version": DiagnosticPreset(
        name="node_version",
        args=["node", "--version"],
        risk=RiskLevel.LOW,
        description="Check installed Node.js version.",
    ),
    "pip_list": DiagnosticPreset(
        name="pip_list",
        args=["python", "-m", "pip", "list"],
        risk=RiskLevel.LOW,
        description="List installed Python packages.",
    ),
    "git_status": DiagnosticPreset(
        name="git_status",
        args=["git", "status", "--short"],
        risk=RiskLevel.LOW,
        description="Check current Git working tree status.",
    ),
    "pytest": DiagnosticPreset(
        name="pytest",
        args=["python", "-m", "pytest", "-q"],
        risk=RiskLevel.LOW,
        description="Run project pytest suite.",
    ),
}

_HIGH_RISK_PATTERNS = re.compile(
    r"(?i)\b(rm\s+-rf|del\s+/|format\b|diskpart|reg\s+(delete|add)|bcdedit|net\s+user|"
    r"powershell.*-enc|invoke-expression|\biex\b|runas|start-process.*-verb\s+runas|"
    r"set-executionpolicy|shutdown|restart-computer|remove-item.*-recurse)\b"
)

_MEDIUM_RISK_PATTERNS = re.compile(
    r"(?i)\b(pip\s+install|npm\s+install|pnpm\s+add|mkdir|new-item|set-content|copy-item|move-item)\b"
)


class ShellController:
    """Safe diagnostic and risk-classified command runner."""

    MAX_OUTPUT_CHARS = 4000
    DEFAULT_TIMEOUT_SECONDS = 15.0

    @staticmethod
    def classify_risk(command_text: str) -> RiskLevel:
        cmd = (command_text or "").strip()
        if not cmd:
            return RiskLevel.HIGH
        if _HIGH_RISK_PATTERNS.search(cmd):
            return RiskLevel.HIGH
        if _MEDIUM_RISK_PATTERNS.search(cmd):
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def run_diagnostic(
        self,
        preset_name: str,
        *,
        cwd: Optional[str] = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> Dict[str, Any]:
        preset = _DIAGNOSTIC_PRESETS.get((preset_name or "").strip().lower())
        if preset is None:
            return {
                "success": False,
                "message": f"Unknown diagnostic preset '{preset_name}'. Allowed: {sorted(_DIAGNOSTIC_PRESETS.keys())}",
            }
        return self._exec_args(preset.args, cwd=cwd, timeout_seconds=timeout_seconds)

    def inspect_log_file(
        self,
        log_path: str,
        *,
        tail_lines: int = 80,
    ) -> Dict[str, Any]:
        path = Path(log_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            return {"success": False, "message": f"Log file not found: {path}"}
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-max(1, min(tail_lines, 300)) :])[: self.MAX_OUTPUT_CHARS]
        return {
            "success": True,
            "message": f"Read last {min(len(lines), tail_lines)} lines of {path.name}.",
            "path": str(path),
            "content": tail,
        }

    def run_approved_powershell(
        self,
        command: str,
        *,
        confirmed: bool = False,
        cwd: Optional[str] = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> Dict[str, Any]:
        """
        Execute a PowerShell command only if risk is LOW or explicitly confirmed.
        HIGH-risk commands are never executed automatically.
        """
        risk = self.classify_risk(command)
        if risk == RiskLevel.HIGH and not confirmed:
            return {
                "success": False,
                "requires_confirmation": True,
                "risk": risk.value,
                "message": "High-risk command blocked. Explicit user confirmation is required.",
            }
        if risk == RiskLevel.MEDIUM and not confirmed:
            return {
                "success": False,
                "requires_confirmation": True,
                "risk": risk.value,
                "message": "Medium-risk command requires user confirmation.",
            }

        return self._exec_args(
            ["powershell", "-NoProfile", "-Command", command],
            cwd=cwd,
            timeout_seconds=timeout_seconds,
        )

    def _exec_args(
        self,
        args: List[str],
        *,
        cwd: Optional[str] = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> Dict[str, Any]:
        try:
            proc = subprocess.run(
                args,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=max(1.0, min(timeout_seconds, 60.0)),
                shell=False,
            )
            stdout = (proc.stdout or "").strip()[: self.MAX_OUTPUT_CHARS]
            stderr = (proc.stderr or "").strip()[: self.MAX_OUTPUT_CHARS]
            ok = proc.returncode == 0
            return {
                "success": ok,
                "returncode": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "message": stdout if ok and stdout else (stderr or f"Exited with code {proc.returncode}"),
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "message": f"Command timed out after {timeout_seconds:.1f}s.",
            }
        except FileNotFoundError:
            return {
                "success": False,
                "message": f"Executable '{args[0]}' was not found on this system.",
            }
        except Exception as exc:
            return {"success": False, "message": f"Execution failed: {exc}"}
