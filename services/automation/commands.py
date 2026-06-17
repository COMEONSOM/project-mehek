# services/automation/commands.py

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional


class CommandStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    PENDING_CONFIRMATION = "pending_confirmation"
    SKIPPED = "skipped"


@dataclass
class CommandResult:
    status: CommandStatus
    message: str
    data: Dict[str, Any]


CommandHandler = Callable[[Dict[str, Any]], CommandResult]


class CommandRegistry:
    """
    Registers and executes automation commands.

    Use this as the bridge between:
    - router.py
    - planner.py
    - actual computer/browser/task execution
    """

    def __init__(self) -> None:
        self._handlers: Dict[str, CommandHandler] = {}

    def register(self, name: str, handler: CommandHandler) -> None:
        """
        Register a new command handler.
        """
        key = self._normalize(name)
        self._handlers[key] = handler

    def unregister(self, name: str) -> None:
        """
        Remove a command handler.
        """
        key = self._normalize(name)
        self._handlers.pop(key, None)

    def has(self, name: str) -> bool:
        """
        Check whether a handler exists.
        """
        return self._normalize(name) in self._handlers

    def execute(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> CommandResult:
        """
        Execute a registered handler by name.
        """
        key = self._normalize(name)
        handler = self._handlers.get(key)

        if handler is None:
            return CommandResult(
                status=CommandStatus.FAILED,
                message=f"No handler registered for command: {name}",
                data={"command": name, "arguments": arguments or {}},
            )

        try:
            return handler(arguments or {})
        except Exception as exc:
            return CommandResult(
                status=CommandStatus.FAILED,
                message=str(exc),
                data={"command": name, "arguments": arguments or {}},
            )

    def list_commands(self) -> list[str]:
        """
        Return all registered command names.
        """
        return sorted(self._handlers.keys())

    @staticmethod
    def _normalize(name: str) -> str:
        return name.strip().lower().replace(" ", "_").replace("-", "_")


def build_default_registry() -> CommandRegistry:
    """
    Create a registry with a few safe starter handlers.
    Replace these with your real automation implementations later.
    """
    registry = CommandRegistry()

    def noop_handler(arguments: Dict[str, Any]) -> CommandResult:
        return CommandResult(
            status=CommandStatus.SUCCESS,
            message="Command acknowledged.",
            data=arguments,
        )

    def confirm_handler(arguments: Dict[str, Any]) -> CommandResult:
        return CommandResult(
            status=CommandStatus.PENDING_CONFIRMATION,
            message="This command requires confirmation before execution.",
            data=arguments,
        )

    registry.register("open_app", noop_handler)
    registry.register("open_browser", noop_handler)
    registry.register("type_text", noop_handler)
    registry.register("click", noop_handler)
    registry.register("wait", noop_handler)
    registry.register("confirm_required", confirm_handler)

    return registry