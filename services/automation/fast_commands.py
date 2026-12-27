# services/automation/fast_commands.py
"""
Level 1: Deterministic Fast Command Execution Matcher.

Matches explicitly recognizable, unambiguous desktop, browser, profile, and
system-info commands using pure anchored patterns (no AI model, no local LLM)
and routes them directly to the validated CommandRegistry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from services.automation.browser_controller import SUPPORTED_WEBSITES
from services.automation.desktop import _APP_ALIASES

_AMBIGUOUS_TOKENS_RE = re.compile(
    r"\b(and|then|also|after|before|if|maybe|please explain|why|how)\b|\?",
    re.I,
)

_POLITE_PREFIX_RE = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+|hey mehek[,\s]+|mehek[,\s]+)+",
    re.I,
)

_PROFILE_SUFFIX_RE = re.compile(
    r"^(?P<head>.+?)\s+(?:using|with|in)\s+(?:my\s+)?(?P<profile>[a-z0-9 _-]{2,30}?)\s+(?:profile|account)$",
    re.I,
)

_OPEN_CHROME_RE = re.compile(r"^(?:open|launch|start)\s+(?:google\s+)?chrome$", re.I)
_SEARCH_GOOGLE_RE = re.compile(r"^(?:search\s+google\s+for|google\s+search(?:\s+for)?)\s+(?P<query>.+)$", re.I)
_SEARCH_ON_GOOGLE_RE = re.compile(r"^search\s+(?:for\s+)?(?P<query>.+?)\s+on\s+google$", re.I)
_SEARCH_YOUTUBE_RE = re.compile(r"^(?:search\s+youtube\s+for|youtube\s+search(?:\s+for)?)\s+(?P<query>.+)$", re.I)
_OPEN_SITE_RE = re.compile(r"^(?:open|launch|go\s+to)\s+(?P<site>.+)$", re.I)
_OPEN_FOLDER_RE = re.compile(
    r"^open\s+(?:my\s+|the\s+)?(?P<folder>downloads|documents|desktop|pictures|music|videos|home)(?:\s+folder|\s+directory)?$",
    re.I,
)
_TAKE_SCREENSHOT_RE = re.compile(r"^(?:take|capture)\s+(?:a\s+)?(?:screenshot|screen\s*shot)$", re.I)
_VOLUME_RE = re.compile(r"^(?P<act>increase|decrease|mute|unmute)\s+(?:the\s+)?(?:volume|audio|sound)$", re.I)
_DATETIME_RE = re.compile(r"^(?:what(?:'s| is)\s+the\s+(?:current\s+)?(?:date|time|date and time)|current\s+date\s+and\s+time)$", re.I)
_BATTERY_RE = re.compile(r"^(?:check\s+)?(?:my\s+)?battery(?:\s+status)?$", re.I)
_RAM_RE = re.compile(r"^(?:check\s+)?(?:my\s+)?(?:ram|memory)(?:\s+usage)?$", re.I)
_CPU_RE = re.compile(r"^(?:check\s+)?(?:my\s+)?cpu(?:\s+info(?:rmation)?)?$", re.I)
_DISK_RE = re.compile(r"^(?:check\s+)?(?:available\s+)?disk\s+space$", re.I)
_NETWORK_RE = re.compile(r"^(?:check\s+)?(?:network|internet)(?:\s+connectivity|\s+connection)?$", re.I)
_PYTHON_VERSION_RE = re.compile(
    r"^(?:check\s+(?:my\s+|installed\s+)?python(?:\s+version)?|what\s+python\s+version\s+am\s+i\s+using\??|show\s+python\s+version|python\s+version)$",
    re.I,
)
_LATEST_PDF_RE = re.compile(r"^(?:find|get|show)\s+(?:my\s+)?latest\s+pdf(?:\s+file)?$", re.I)
_RECENT_PDFS_RE = re.compile(r"^(?:find|search|show)\s+(?:my\s+)?(?:recent\s+pdfs|pdf\s+files)$", re.I)
_PDF_IN_DOWNLOADS_RE = re.compile(
    r"^(?:find|get|show)\s+(?:my\s+)?(?:(?P<latest>latest)\s+)?pdfs?\s+in\s+downloads$",
    re.I,
)
_LATEST_DOC_RE = re.compile(r"^(?:find|get|show)\s+(?:my\s+)?latest\s+document$", re.I)
_RECENT_FILES_RE = re.compile(r"^(?:show|list|find)\s+(?:my\s+)?recent\s+files$", re.I)
_FIND_DOCS_RE = re.compile(r"^(?:find|search|show|list)\s+my\s+documents$", re.I)


@dataclass(frozen=True)
class FastCommandMatch:
    """Represents an unambiguous deterministic command match."""

    action_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    workflow_steps: Optional[List[Dict[str, Any]]] = None


class FastCommandMatcher:
    """
    Pure deterministic pattern matcher for unambiguous desktop commands.
    Supports user-configured aliases and approved custom workflows.
    Returns None whenever a command is unknown, multi-step, or ambiguous.
    """

    def __init__(
        self,
        *,
        custom_aliases: Optional[Dict[str, str]] = None,
        custom_workflows: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.custom_aliases = {k.lower(): v for k, v in (custom_aliases or {}).items()}
        self.custom_workflows = {k.lower(): v for k, v in (custom_workflows or {}).items()}

    def match(self, text: str) -> Optional[FastCommandMatch]:
        raw = " ".join((text or "").strip().split())
        if not raw:
            return None

        cleaned = _POLITE_PREFIX_RE.sub("", raw).strip().rstrip(".!")
        cleaned = re.sub(r"\s+please$", "", cleaned, flags=re.I).strip()
        if not cleaned:
            return None

        low = cleaned.lower()

        # 0. Approved user-defined custom workflows (exact trigger phrase)
        if low in self.custom_workflows:
            wf = self.custom_workflows[low]
            steps = wf.get("steps", []) if isinstance(wf, dict) else []
            if steps:
                return FastCommandMatch(
                    action_name="custom_workflow",
                    arguments={"trigger": low},
                    workflow_steps=steps,
                )

        # 0b. Approved user-configured command aliases
        if low in self.custom_aliases:
            target_action = self.custom_aliases[low]
            return FastCommandMatch(action_name=target_action, arguments={})

        # Extract optional "... using <Profile> profile/account"
        profile_name: Optional[str] = None
        m_prof = _PROFILE_SUFFIX_RE.match(cleaned)
        if m_prof:
            cleaned = m_prof.group("head").strip()
            profile_name = m_prof.group("profile").strip()

        # Search Google / YouTube (checked before _AMBIGUOUS_TOKENS_RE so queries with "and" work)
        m_g = _SEARCH_GOOGLE_RE.match(cleaned) or _SEARCH_ON_GOOGLE_RE.match(cleaned)
        if m_g:
            query = m_g.group("query").strip(" \"'")
            if query:
                args: Dict[str, Any] = {"query": query}
                if profile_name:
                    args["profile_name"] = profile_name
                return FastCommandMatch(action_name="search_google", arguments=args)
            return None

        m_yt = _SEARCH_YOUTUBE_RE.match(cleaned)
        if m_yt:
            query = m_yt.group("query").strip(" \"'")
            if query:
                args = {"query": query}
                if profile_name:
                    args["profile_name"] = profile_name
                return FastCommandMatch(action_name="search_youtube", arguments=args)
            return None

        # Check Python version before _AMBIGUOUS_TOKENS_RE ("What Python version am I using?")
        if _PYTHON_VERSION_RE.match(cleaned):
            return FastCommandMatch(
                action_name="run_diagnostic",
                arguments={"preset_name": "python_version"},
            )

        # Reject multi-clause or question-like inputs for remaining commands
        if _AMBIGUOUS_TOKENS_RE.search(cleaned):
            return None

        if _OPEN_CHROME_RE.match(cleaned):
            args = {"profile_name": profile_name} if profile_name else {}
            return FastCommandMatch(action_name="open_chrome", arguments=args)

        m_folder = _OPEN_FOLDER_RE.match(cleaned)
        if m_folder:
            return FastCommandMatch(
                action_name="open_folder",
                arguments={"folder": m_folder.group("folder").lower()},
            )

        if _TAKE_SCREENSHOT_RE.match(cleaned):
            return FastCommandMatch(action_name="take_screenshot", arguments={})

        m_vol = _VOLUME_RE.match(cleaned)
        if m_vol:
            return FastCommandMatch(
                action_name="adjust_volume",
                arguments={"action": m_vol.group("act").lower()},
            )

        if _DATETIME_RE.match(cleaned):
            return FastCommandMatch(action_name="get_datetime", arguments={})
        if _BATTERY_RE.match(cleaned):
            return FastCommandMatch(action_name="get_battery_status", arguments={})
        if _RAM_RE.match(cleaned):
            return FastCommandMatch(action_name="get_ram_usage", arguments={})
        if _CPU_RE.match(cleaned):
            return FastCommandMatch(action_name="get_cpu_info", arguments={})
        if _DISK_RE.match(cleaned):
            return FastCommandMatch(action_name="get_disk_space", arguments={})
        if _NETWORK_RE.match(cleaned):
            return FastCommandMatch(action_name="check_network_connectivity", arguments={})

        if _LATEST_PDF_RE.match(cleaned):
            return FastCommandMatch(
                action_name="search_pdfs",
                arguments={"sort_by_recent": True, "latest_only": True},
            )
        if _RECENT_PDFS_RE.match(cleaned):
            return FastCommandMatch(
                action_name="search_pdfs",
                arguments={"sort_by_recent": True, "latest_only": False},
            )
        m_pdf_dl = _PDF_IN_DOWNLOADS_RE.match(cleaned)
        if m_pdf_dl:
            return FastCommandMatch(
                action_name="search_pdfs",
                arguments={
                    "folder": "downloads",
                    "sort_by_recent": True,
                    "latest_only": bool(m_pdf_dl.group("latest")),
                },
            )
        if _LATEST_DOC_RE.match(cleaned):
            return FastCommandMatch(
                action_name="search_documents",
                arguments={"sort_by_recent": True, "latest_only": True},
            )
        if _RECENT_FILES_RE.match(cleaned):
            return FastCommandMatch(
                action_name="recent_files",
                arguments={"folder": "downloads"},
            )
        if _FIND_DOCS_RE.match(cleaned):
            return FastCommandMatch(
                action_name="search_documents",
                arguments={"sort_by_recent": True, "latest_only": False},
            )

        # Open supported website or allowlisted desktop application
        m_open = _OPEN_SITE_RE.match(cleaned)
        if m_open:
            target = m_open.group("site").strip().lower()
            if target in SUPPORTED_WEBSITES:
                args = {"url": SUPPORTED_WEBSITES[target]}
                if profile_name:
                    args["profile_name"] = profile_name
                return FastCommandMatch(action_name="open_website", arguments=args)
            if target in _APP_ALIASES:
                return FastCommandMatch(
                    action_name="launch_application",
                    arguments={"app_name": target},
                )

        return None
