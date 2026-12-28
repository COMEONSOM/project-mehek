# services/automation/commands.py

from __future__ import annotations

import concurrent.futures
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from google.genai import types

from configs.settings import settings
from services.automation import desktop
from services.automation.browser_controller import BrowserController
from services.automation.chrome_profiles import ChromeProfileManager
from services.automation.file_manager import FileManager
from services.automation.shell_controller import ShellController
from services.automation.windows_controller import WindowsController

logger = logging.getLogger(__name__)


class CommandStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    PENDING_CONFIRMATION = "pending_confirmation"
    SKIPPED = "skipped"


@dataclass
class CommandResult:
    status: CommandStatus
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    needs_followup_reasoning: bool = False


CommandHandler = Callable[[Dict[str, Any]], CommandResult]


@dataclass
class ActionDefinition:
    """Validated action metadata + Gemini function declaration schema."""

    name: str
    description: str
    parameters_schema: Dict[str, Any]
    handler: CommandHandler
    requires_confirmation: bool = False
    needs_followup_reasoning: bool = False
    timeout_seconds: float = 15.0

    def to_function_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters=self.parameters_schema,
        )


class CommandRegistry:
    """
    Strict action registry with validated function names, parameter schemas,
    execution timeouts, and confirmation gates for sensitive actions.
    """

    def __init__(self) -> None:
        self._actions: Dict[str, ActionDefinition] = {}

    def register_action(self, action: ActionDefinition) -> None:
        key = self._normalize(action.name)
        action.name = key
        self._actions[key] = action

    def register(
        self,
        name: str,
        handler: CommandHandler,
        *,
        description: str = "",
        parameters_schema: Optional[Dict[str, Any]] = None,
        requires_confirmation: bool = False,
        needs_followup_reasoning: bool = False,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        key = self._normalize(name)
        self._actions[key] = ActionDefinition(
            name=key,
            description=description or f"Execute {key}",
            parameters_schema=parameters_schema or {"type": "OBJECT", "properties": {}},
            handler=handler,
            requires_confirmation=requires_confirmation,
            needs_followup_reasoning=needs_followup_reasoning,
            timeout_seconds=timeout_seconds or settings.action_timeout_seconds,
        )

    def unregister(self, name: str) -> None:
        self._actions.pop(self._normalize(name), None)

    def has(self, name: str) -> bool:
        return self._normalize(name) in self._actions

    def get(self, name: str) -> Optional[ActionDefinition]:
        return self._actions.get(self._normalize(name))

    def list_commands(self) -> List[str]:
        return sorted(self._actions.keys())

    def get_gemini_tools(self) -> List[types.Tool]:
        """Build Gemini Function Calling Tool declarations for all registered actions."""
        if not self._actions:
            return []
        declarations = [
            action.to_function_declaration() for action in self._actions.values()
        ]
        return [types.Tool(function_declarations=declarations)]

    def execute(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        confirmed: bool = False,
    ) -> CommandResult:
        """
        Validate and execute a registered action with timeout and confirmation checks.
        """
        key = self._normalize(name)
        action = self._actions.get(key)
        args = arguments if isinstance(arguments, dict) else {}

        if action is None:
            return CommandResult(
                status=CommandStatus.FAILED,
                message=f"Action '{name}' is not registered in the allowlisted command registry.",
                data={"command": name, "arguments": args},
            )

        validation_error = self._validate_arguments(action.parameters_schema, args)
        if validation_error:
            return CommandResult(
                status=CommandStatus.FAILED,
                message=validation_error,
                data={"command": key, "arguments": args},
            )

        if action.requires_confirmation and settings.confirm_risky and not confirmed:
            return CommandResult(
                status=CommandStatus.PENDING_CONFIRMATION,
                message=f"Action '{key}' requires explicit user confirmation before execution.",
                data={"command": key, "arguments": args, "requires_confirmation": True},
            )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(action.handler, args)
                result = future.result(timeout=action.timeout_seconds)
                result.needs_followup_reasoning = action.needs_followup_reasoning
                return result
        except concurrent.futures.TimeoutError:
            return CommandResult(
                status=CommandStatus.FAILED,
                message=f"Action '{key}' timed out after {action.timeout_seconds:.1f}s.",
                data={"command": key, "arguments": args},
            )
        except Exception as exc:
            logger.exception("CommandRegistry execution error for %s", key)
            return CommandResult(
                status=CommandStatus.FAILED,
                message=f"Action '{key}' failed: {exc}",
                data={"command": key, "arguments": args},
            )

    @staticmethod
    def _validate_arguments(schema: Dict[str, Any], args: Dict[str, Any]) -> Optional[str]:
        required = schema.get("required", []) or []
        for field_name in required:
            val = args.get(field_name)
            if val is None or (isinstance(val, str) and not val.strip()):
                return f"Missing required argument '{field_name}'."
        return None

    @staticmethod
    def _normalize(name: str) -> str:
        return name.strip().lower().replace(" ", "_").replace("-", "_")


def _wrap_desktop_result(
    payload: Dict[str, Any],
    *,
    needs_followup_reasoning: bool = False,
) -> CommandResult:
    ok = bool(payload.get("success", False))
    message = str(payload.get("message", "Done." if ok else "Action failed."))
    return CommandResult(
        status=CommandStatus.SUCCESS if ok else CommandStatus.FAILED,
        message=message,
        data=payload,
        needs_followup_reasoning=needs_followup_reasoning,
    )


def build_default_registry() -> CommandRegistry:
    """
    Create the default deterministic action registry for all AI providers
    and the Level 1 Fast Command Matcher.
    """
    registry = CommandRegistry()
    profile_mgr = ChromeProfileManager()
    browser_ctrl = BrowserController(profile_mgr)
    win_ctrl = WindowsController()
    file_mgr = FileManager()
    shell_ctrl = ShellController()

    registry.register(
        "open_chrome",
        lambda args: _wrap_desktop_result(
            profile_mgr.open_in_profile(
                url=args.get("url"),
                profile_name=args.get("profile_name"),
            )
            if args.get("profile_name")
            else desktop.open_chrome(url=args.get("url"))
        ),
        description="Open Google Chrome browser, optionally using a named profile and/or navigating to a URL.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "url": {
                    "type": "STRING",
                    "description": "Optional website URL to open in Chrome.",
                },
                "profile_name": {
                    "type": "STRING",
                    "description": "Optional Chrome profile name or alias (e.g. Personal, Work, University).",
                },
            },
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "search_google",
        lambda args: _wrap_desktop_result(
            browser_ctrl.search_google(
                query=str(args.get("query", "")),
                profile_name=args.get("profile_name"),
            )
        ),
        description="Search Google for a topic or query, optionally using a specific Chrome profile.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "The search query to look up on Google.",
                },
                "profile_name": {
                    "type": "STRING",
                    "description": "Optional Chrome profile name or alias.",
                },
            },
            "required": ["query"],
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "search_youtube",
        lambda args: _wrap_desktop_result(
            browser_ctrl.search_youtube(
                query=str(args.get("query", "")),
                profile_name=args.get("profile_name"),
            )
        ),
        description="Search YouTube for a video or topic, optionally using a specific Chrome profile.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "YouTube search query."},
                "profile_name": {"type": "STRING", "description": "Optional Chrome profile name or alias."},
            },
            "required": ["query"],
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "search_web",
        lambda args: _wrap_desktop_result(
            browser_ctrl.search_web(
                query=str(args.get("query", "")),
                search_provider=str(args.get("search_provider", "google")),
                browser=args.get("browser"),
                profile_name=args.get("profile_name"),
            )
        ),
        description="Search the web using a specified search provider (google, bing, duckduckgo, youtube) and browser/profile.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING"},
                "search_provider": {"type": "STRING"},
                "browser": {"type": "STRING"},
                "profile_name": {"type": "STRING"},
            },
            "required": ["query"],
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "open_website",
        lambda args: _wrap_desktop_result(
            browser_ctrl.open_site(
                site_or_url=str(args.get("url", "")),
                profile_name=args.get("profile_name"),
                browser=args.get("browser"),
            )
        ),
        description="Open a website or supported service (YouTube, WhatsApp Web, Gmail, Instagram, GitHub, etc.), optionally in a specific browser or Chrome profile.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "url": {
                    "type": "STRING",
                    "description": "Website name or URL to open.",
                },
                "profile_name": {
                    "type": "STRING",
                    "description": "Optional Chrome profile name or alias.",
                },
                "browser": {
                    "type": "STRING",
                    "description": "Optional browser (chrome, edge, firefox).",
                },
            },
            "required": ["url"],
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "list_chrome_profiles",
        lambda args: _wrap_desktop_result(browser_ctrl.list_chrome_profiles()),
        description="List installed Google Chrome profiles and configured aliases.",
        needs_followup_reasoning=False,
    )

    registry.register(
        "launch_application",
        lambda args: _wrap_desktop_result(
            desktop.launch_application(app_name=str(args.get("app_name", "")))
        ),
        description="Launch an installed desktop application by name (e.g. notepad, calculator, vscode, spotify, explorer).",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "app_name": {
                    "type": "STRING",
                    "description": "Name of the installed application to launch.",
                }
            },
            "required": ["app_name"],
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "open_folder",
        lambda args: _wrap_desktop_result(desktop.open_folder(folder=str(args.get("folder", "")))),
        description="Open a local folder in File Explorer (e.g. downloads, documents, desktop, or a folder path).",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "folder": {
                    "type": "STRING",
                    "description": "Folder name alias (downloads, documents, desktop, pictures, home) or path.",
                }
            },
            "required": ["folder"],
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "find_local_document",
        lambda args: _wrap_desktop_result(
            desktop.find_local_document(
                query=str(args.get("query", "")),
                folder=args.get("folder"),
            ),
            needs_followup_reasoning=True,
        ),
        description="Search local user folders (Documents, Desktop, Downloads) for a file matching a name.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "Filename or partial filename to search for.",
                },
                "folder": {
                    "type": "STRING",
                    "description": "Optional specific folder alias or path to search within.",
                },
            },
            "required": ["query"],
        },
        needs_followup_reasoning=True,
    )

    registry.register(
        "take_screenshot",
        lambda args: _wrap_desktop_result(
            desktop.take_screenshot(filename=args.get("filename"))
        ),
        description="Take a screenshot of the current primary display and save it.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "filename": {
                    "type": "STRING",
                    "description": "Optional output filename for the screenshot.",
                }
            },
        },
        needs_followup_reasoning=False,
    )

    registry.register(
        "list_files",
        lambda args: _wrap_desktop_result(
            desktop.list_files(folder=str(args.get("folder", "desktop"))),
            needs_followup_reasoning=True,
        ),
        description="List files and subdirectories in a local folder.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "folder": {
                    "type": "STRING",
                    "description": "Folder alias or path to list.",
                }
            },
            "required": ["folder"],
        },
        needs_followup_reasoning=True,
    )

    registry.register(
        "read_file_text",
        lambda args: _wrap_desktop_result(
            desktop.read_file_text(file_path=str(args.get("file_path", ""))),
            needs_followup_reasoning=True,
        ),
        description="Read text content from a local file.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "file_path": {
                    "type": "STRING",
                    "description": "Path to the local file to read.",
                }
            },
            "required": ["file_path"],
        },
        needs_followup_reasoning=True,
    )

    registry.register(
        "create_or_update_file",
        lambda args: _wrap_desktop_result(
            desktop.create_or_update_file(
                file_path=str(args.get("file_path", "")),
                content=str(args.get("content", "")),
            )
        ),
        description="Create or overwrite a local text file. Requires user confirmation.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "file_path": {
                    "type": "STRING",
                    "description": "Destination file path.",
                },
                "content": {
                    "type": "STRING",
                    "description": "Text content to write to the file.",
                },
            },
            "required": ["file_path", "content"],
        },
        requires_confirmation=True,
        needs_followup_reasoning=False,
    )

    registry.register(
        "delete_file",
        lambda args: _wrap_desktop_result(
            desktop.delete_file(file_path=str(args.get("file_path", "")))
        ),
        description="Delete a local file. Destructive action that requires explicit user confirmation.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "file_path": {
                    "type": "STRING",
                    "description": "Path to the file to delete.",
                }
            },
            "required": ["file_path"],
        },
        requires_confirmation=True,
        needs_followup_reasoning=False,
    )

    # ── Windows OS Information & Control ──────────────────────────────────────
    registry.register(
        "get_datetime",
        lambda args: _wrap_desktop_result(win_ctrl.get_datetime()),
        description="Get the current local date and time.",
        needs_followup_reasoning=False,
    )
    registry.register(
        "get_battery_status",
        lambda args: _wrap_desktop_result(win_ctrl.get_battery_status()),
        description="Check current battery percentage and charging status.",
        needs_followup_reasoning=False,
    )
    registry.register(
        "get_ram_usage",
        lambda args: _wrap_desktop_result(win_ctrl.get_ram_usage()),
        description="Check current system RAM usage.",
        needs_followup_reasoning=False,
    )
    registry.register(
        "get_cpu_info",
        lambda args: _wrap_desktop_result(win_ctrl.get_cpu_info()),
        description="Check CPU processor and core count information.",
        needs_followup_reasoning=False,
    )
    registry.register(
        "get_disk_space",
        lambda args: _wrap_desktop_result(win_ctrl.get_disk_space(drive=str(args.get("drive", "C:\\")))),
        description="Check available disk space on a drive.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"drive": {"type": "STRING", "description": "Drive path, e.g. C:\\"}},
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "check_network_connectivity",
        lambda args: _wrap_desktop_result(win_ctrl.check_network_connectivity()),
        description="Check whether the computer has active internet connectivity.",
        needs_followup_reasoning=False,
    )
    registry.register(
        "list_running_applications",
        lambda args: _wrap_desktop_result(win_ctrl.list_running_applications(), needs_followup_reasoning=True),
        description="List currently running Windows application processes.",
        needs_followup_reasoning=True,
    )
    registry.register(
        "adjust_volume",
        lambda args: _wrap_desktop_result(win_ctrl.adjust_volume(action=str(args.get("action", "mute")), steps=int(args.get("steps", 3)))),
        description="Adjust system audio volume (up, down, mute, unmute).",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "action": {"type": "STRING", "description": "up, down, mute, or unmute"},
                "steps": {"type": "INTEGER", "description": "Optional volume step count"},
            },
            "required": ["action"],
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "set_brightness",
        lambda args: _wrap_desktop_result(win_ctrl.set_brightness(level=int(args.get("level", 70)))),
        description="Set screen brightness percentage (0-100) if supported.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"level": {"type": "INTEGER", "description": "Brightness 0-100"}},
            "required": ["level"],
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "change_wallpaper",
        lambda args: _wrap_desktop_result(win_ctrl.change_wallpaper(image_path=str(args.get("image_path", "")))),
        description="Change the Windows desktop wallpaper to an image file. Requires confirmation.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"image_path": {"type": "STRING", "description": "Path to wallpaper image"}},
            "required": ["image_path"],
        },
        requires_confirmation=True,
        needs_followup_reasoning=False,
    )
    registry.register(
        "lock_workstation",
        lambda args: _wrap_desktop_result(win_ctrl.lock_workstation()),
        description="Lock the Windows workstation. Requires confirmation.",
        requires_confirmation=True,
        needs_followup_reasoning=False,
    )

    # ── Extended File & Shell Operations ──────────────────────────────────────
    registry.register(
        "search_pdfs",
        lambda args: _wrap_desktop_result(
            file_mgr.search_documents(
                query=str(args.get("query", "")),
                extension=".pdf",
                folder=args.get("folder"),
                sort_by_recent=bool(args.get("sort_by_recent", False)),
                latest_only=bool(args.get("latest_only", False)),
            ),
            needs_followup_reasoning=True,
        ),
        description="Search local folders for PDF files matching an optional keyword.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Optional keyword in filename"},
                "folder": {"type": "STRING", "description": "Optional folder alias or path"},
                "sort_by_recent": {"type": "BOOLEAN", "description": "Sort newest first"},
                "latest_only": {"type": "BOOLEAN", "description": "Return only the newest matching PDF"},
            },
        },
        needs_followup_reasoning=True,
    )
    registry.register(
        "search_documents",
        lambda args: _wrap_desktop_result(
            file_mgr.search_documents(
                query=str(args.get("query", "")),
                extension=args.get("extension"),
                folder=args.get("folder"),
                sort_by_recent=bool(args.get("sort_by_recent", False)),
                latest_only=bool(args.get("latest_only", False)),
            ),
            needs_followup_reasoning=True,
        ),
        description="Search local folders (Downloads, Documents, Desktop) for documents.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING"},
                "extension": {"type": "STRING"},
                "folder": {"type": "STRING"},
                "sort_by_recent": {"type": "BOOLEAN"},
                "latest_only": {"type": "BOOLEAN"},
            },
        },
        needs_followup_reasoning=True,
    )
    registry.register(
        "recent_files",
        lambda args: _wrap_desktop_result(
            file_mgr.recent_files(folder=str(args.get("folder", "downloads"))),
            needs_followup_reasoning=True,
        ),
        description="List recently modified files in a folder (default: downloads).",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"folder": {"type": "STRING", "description": "Folder alias or path"}},
        },
        needs_followup_reasoning=True,
    )
    registry.register(
        "create_folder",
        lambda args: _wrap_desktop_result(file_mgr.create_folder(folder_path=str(args.get("folder_path", "")))),
        description="Create a new local folder.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"folder_path": {"type": "STRING", "description": "Folder path to create"}},
            "required": ["folder_path"],
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "rename_file",
        lambda args: _wrap_desktop_result(
            file_mgr.rename_file(source_path=str(args.get("source_path", "")), new_name=str(args.get("new_name", "")))
        ),
        description="Rename a local file. Requires confirmation.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {
                "source_path": {"type": "STRING"},
                "new_name": {"type": "STRING"},
            },
            "required": ["source_path", "new_name"],
        },
        requires_confirmation=True,
        needs_followup_reasoning=False,
    )
    registry.register(
        "copy_file",
        lambda args: _wrap_desktop_result(
            file_mgr.copy_file(source_path=str(args.get("source_path", "")), destination_path=str(args.get("destination_path", "")))
        ),
        description="Copy a local file to a destination.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"source_path": {"type": "STRING"}, "destination_path": {"type": "STRING"}},
            "required": ["source_path", "destination_path"],
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "move_file",
        lambda args: _wrap_desktop_result(
            file_mgr.move_file(source_path=str(args.get("source_path", "")), destination_path=str(args.get("destination_path", "")))
        ),
        description="Move a local file to a destination. Requires confirmation.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"source_path": {"type": "STRING"}, "destination_path": {"type": "STRING"}},
            "required": ["source_path", "destination_path"],
        },
        requires_confirmation=True,
        needs_followup_reasoning=False,
    )
    registry.register(
        "extract_zip",
        lambda args: _wrap_desktop_result(
            file_mgr.extract_zip(zip_path=str(args.get("zip_path", "")), destination_folder=args.get("destination_folder"))
        ),
        description="Extract a ZIP archive safely.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"zip_path": {"type": "STRING"}, "destination_folder": {"type": "STRING"}},
            "required": ["zip_path"],
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "find_duplicates",
        lambda args: _wrap_desktop_result(
            file_mgr.find_duplicates(folder=str(args.get("folder", "downloads"))),
            needs_followup_reasoning=True,
        ),
        description="Find duplicate files in a folder by SHA-256 content hash.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"folder": {"type": "STRING"}},
        },
        needs_followup_reasoning=True,
    )
    registry.register(
        "run_diagnostic",
        lambda args: _wrap_desktop_result(
            shell_ctrl.run_diagnostic(preset_name=str(args.get("preset_name", ""))),
            needs_followup_reasoning=True,
        ),
        description="Run a safe, read-only diagnostic preset (python_version, node_version, pip_list, git_status, pytest).",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"preset_name": {"type": "STRING"}},
            "required": ["preset_name"],
        },
        needs_followup_reasoning=True,
    )

    from services.automation.app_discovery import get_app_discovery
    from services.automation.execution_verifier import (
        find_windows,
        get_execution_ledger,
        is_pid_running,
        maximize_window as _maximize_win,
    )

    def _discover_app_handler(args: Dict[str, Any]) -> CommandResult:
        name = str(args.get("app_name", "")).strip()
        engine = get_app_discovery()
        if not name:
            apps = engine.discover_all(save=True)
            return CommandResult(
                status=CommandStatus.SUCCESS,
                message=f"Discovered {len(apps)} installed applications.",
                data={"count": len(apps)},
            )
        rec = engine.resolve_or_discover(name)
        if rec is None:
            return CommandResult(
                status=CommandStatus.FAILED,
                message=f"Could not discover '{name}' on this system.",
            )
        return CommandResult(
            status=CommandStatus.SUCCESS,
            message=f"Found {rec.display_name} at {rec.launch_target} (source: {rec.discovery_source}).",
            data=rec.to_dict(),
        )

    def _verify_app_handler(args: Dict[str, Any]) -> CommandResult:
        ledger = get_execution_ledger()
        last = ledger.last_launch
        pid = args.get("pid") or (last.pid if last else None)
        app_name = str(args.get("app_name") or (last.app_name if last else "")).strip()
        running = is_pid_running(int(pid)) if pid else False
        wins = find_windows(pid=int(pid) if pid else None, title_hint=app_name or None)
        if running or wins:
            title = wins[0].title if wins else None
            return CommandResult(
                status=CommandStatus.SUCCESS,
                message=f"{app_name or 'Application'} is running"
                + (f" (PID {pid})" if pid else "")
                + (f" with window '{title}'." if title else "."),
                data={"running": True, "pid": pid, "window_title": title, "window_visible": bool(wins)},
            )
        return CommandResult(
            status=CommandStatus.FAILED,
            message=f"No active process or visible window found for {app_name or 'the last launched application'}.",
            data={"running": False, "pid": pid},
        )

    def _maximize_window_handler(args: Dict[str, Any]) -> CommandResult:
        ledger = get_execution_ledger()
        last = ledger.last_launch
        title_hint = str(args.get("title_hint") or (last.app_name if last else "")).strip() or None
        pid = args.get("pid") or (last.pid if last else None)
        return _wrap_desktop_result(_maximize_win(pid=int(pid) if pid else None, title_hint=title_hint))

    def _inspect_window_handler(args: Dict[str, Any]) -> CommandResult:
        title_hint = str(args.get("title_hint", "")).strip() or None
        pid = args.get("pid")
        wins = find_windows(pid=int(pid) if pid else None, title_hint=title_hint)
        return CommandResult(
            status=CommandStatus.SUCCESS,
            message=f"Found {len(wins)} matching visible window(s).",
            data={"windows": [{"hwnd": w.hwnd, "pid": w.pid, "title": w.title} for w in wins]},
        )

    registry.register(
        "discover_application",
        _discover_app_handler,
        description="Discover installed Windows applications or resolve a specific app's launch target.",
        parameters_schema={"type": "OBJECT", "properties": {"app_name": {"type": "STRING"}}},
        needs_followup_reasoning=False,
    )
    registry.register(
        "verify_application",
        _verify_app_handler,
        description="Verify whether a launched application process and visible window are running.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"app_name": {"type": "STRING"}, "pid": {"type": "INTEGER"}},
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "maximize_window",
        _maximize_window_handler,
        description="Maximize and focus a visible application window.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"title_hint": {"type": "STRING"}, "pid": {"type": "INTEGER"}},
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "inspect_window",
        _inspect_window_handler,
        description="Inspect visible top-level windows by PID or title hint.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"title_hint": {"type": "STRING"}, "pid": {"type": "INTEGER"}},
        },
        needs_followup_reasoning=False,
    )

    from services.automation.environment_discovery import get_environment_discovery

    registry.register(
        "open_settings_page",
        lambda args: _wrap_desktop_result(
            get_environment_discovery().open_settings_page(str(args.get("target", "windows_settings")))
        ),
        description="Open a specific Windows Settings page (e.g. personalization_background, bluetooth, display, sound, wifi_network, windows_update).",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"target": {"type": "STRING"}},
            "required": ["target"],
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "discover_wallpapers",
        lambda args: CommandResult(
            status=CommandStatus.SUCCESS,
            message=f"Found {len(cands := [c.to_dict() for c in get_environment_discovery().discover_wallpaper_images(limit=int(args.get('limit', 12)))])} wallpaper image(s).",
            data={"candidates": cands},
        ),
        description="Discover available wallpaper images in Pictures, Desktop, Downloads, and Windows Wallpaper folders.",
        parameters_schema={"type": "OBJECT", "properties": {"limit": {"type": "INTEGER"}}},
        needs_followup_reasoning=False,
    )
    registry.register(
        "apply_wallpaper",
        lambda args: _wrap_desktop_result(
            get_environment_discovery().set_wallpaper_verified(str(args.get("image_path", "")))
        ),
        description="Apply a verified image file as the Windows desktop wallpaper.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"image_path": {"type": "STRING"}},
            "required": ["image_path"],
        },
        requires_confirmation=True,
        needs_followup_reasoning=False,
    )
    registry.register(
        "adjust_brightness",
        lambda args: _wrap_desktop_result(
            get_environment_discovery().adjust_brightness(
                level=args.get("level"),
                delta=int(args.get("delta", 0)),
            )
        ),
        description="Adjust display brightness by level (0-100) or relative delta.",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"level": {"type": "INTEGER"}, "delta": {"type": "INTEGER"}},
        },
        needs_followup_reasoning=False,
    )
    registry.register(
        "get_environment_summary",
        lambda _args: CommandResult(
            status=CommandStatus.SUCCESS,
            message="Environment capability summary retrieved.",
            data=get_environment_discovery().build_capability_summary(save=True),
        ),
        description="Inspect OS metadata, Windows Known Folders, and supported Settings destinations.",
        parameters_schema={"type": "OBJECT", "properties": {}},
        needs_followup_reasoning=False,
    )

    return registry
