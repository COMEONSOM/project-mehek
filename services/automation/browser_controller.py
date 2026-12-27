# services/automation/browser_controller.py
"""
Deterministic Browser & Website Controller.

Supports common websites, URL-encoded search queries, and Chrome profile-aware
launching without modifying existing Chrome profile data or credentials.
"""

from __future__ import annotations

import urllib.parse
import webbrowser
from typing import Any, Dict, Optional

from services.automation.chrome_profiles import ChromeProfileManager

SUPPORTED_WEBSITES: Dict[str, str] = {
    "google": "https://www.google.com",
    "google search": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "whatsapp": "https://web.whatsapp.com",
    "whatsapp web": "https://web.whatsapp.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "gmail": "https://mail.google.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google maps": "https://maps.google.com",
    "maps": "https://maps.google.com",
    "linkedin": "https://www.linkedin.com",
    "github": "https://github.com",
    "google ai studio": "https://aistudio.google.com",
    "ai studio": "https://aistudio.google.com",
}


class BrowserController:
    """High-level deterministic browser launcher with Chrome profile support."""

    def __init__(self, profile_manager: Optional[ChromeProfileManager] = None) -> None:
        self.profile_manager = profile_manager or ChromeProfileManager()

    def open_site(
        self,
        site_or_url: str,
        *,
        profile_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw = (site_or_url or "").strip()
        if not raw:
            return {"success": False, "message": "Website name or URL cannot be empty."}

        key = raw.lower()
        url = SUPPORTED_WEBSITES.get(key)
        if not url:
            if " " in raw:
                return {"success": False, "message": f"Unsupported website: {raw}"}
            url = raw if raw.startswith(("http://", "https://")) else f"https://{raw}"

        parsed = urllib.parse.urlparse(url)
        domain = parsed.netloc.lower()
        if not domain:
            return {"success": False, "message": f"Invalid URL: {url}"}

        if profile_name:
            return self.profile_manager.open_in_profile(
                url=url,
                profile_name=profile_name,
                website_domain=domain,
            )

        # Resolve via ChromeProfileManager so multi-profile selection is honored
        res = self.profile_manager.resolve_profile(website_domain=domain)
        if res.needs_selection:
            return {
                "success": False,
                "needs_selection": True,
                "message": res.message,
                "available_profiles": [
                    {"directory": p.directory, "display_name": p.display_name, "alias": p.alias}
                    for p in res.available_profiles
                ],
            }
        if res.resolved and res.profile is not None:
            return self.profile_manager.open_in_profile(
                url=url,
                profile_name=res.profile.directory,
                website_domain=domain,
            )

        webbrowser.open(url)
        return {"success": True, "message": f"Opened {url}.", "url": url}

    def search_youtube(
        self,
        query: str,
        *,
        profile_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        cleaned = (query or "").strip()
        if not cleaned:
            return {"success": False, "message": "YouTube search query cannot be empty."}
        encoded = urllib.parse.quote_plus(cleaned)
        url = f"https://www.youtube.com/results?search_query={encoded}"
        res = self.profile_manager.open_in_profile(
            url=url,
            profile_name=profile_name,
            website_domain="www.youtube.com",
        )
        if not res.get("success") and not res.get("needs_selection"):
            webbrowser.open(url)
            res = {"success": True, "url": url}
        if res.get("success"):
            res["message"] = f"Searched YouTube for '{cleaned}'."
            res["query"] = cleaned
        return res

    def search_google(
        self,
        query: str,
        *,
        profile_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        cleaned = (query or "").strip()
        if not cleaned:
            return {"success": False, "message": "Google search query cannot be empty."}
        encoded = urllib.parse.quote_plus(cleaned)
        url = f"https://www.google.com/search?q={encoded}"
        res = self.profile_manager.open_in_profile(
            url=url,
            profile_name=profile_name,
            website_domain="www.google.com",
        )
        if not res.get("success") and not res.get("needs_selection"):
            webbrowser.open(url)
            res = {"success": True, "url": url}
        if res.get("success"):
            res["message"] = f"Searched Google for '{cleaned}'."
            res["query"] = cleaned
        return res

    def list_chrome_profiles(self) -> Dict[str, Any]:
        profiles = self.profile_manager.discover_profiles()
        return {
            "success": True,
            "message": f"Found {len(profiles)} Chrome profile(s).",
            "profiles": [
                {
                    "directory": p.directory,
                    "display_name": p.display_name,
                    "alias": p.alias,
                }
                for p in profiles
            ],
        }
