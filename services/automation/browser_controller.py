# services/automation/browser_controller.py
"""
Deterministic Browser & Website Controller.

Supports common websites, URL-encoded search queries, and Chrome profile-aware
launching without modifying existing Chrome profile data or credentials.
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

from services.automation.chrome_profiles import ChromeProfileManager

SEARCH_PROVIDER_URLS: Dict[str, str] = {
    "google": "https://www.google.com/search?q={q}",
    "bing": "https://www.bing.com/search?q={q}",
    "duckduckgo": "https://duckduckgo.com/?q={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
}

_BROWSER_EXECUTABLES: Dict[str, list[str]] = {
    "edge": [
        "msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
    "firefox": [
        "firefox.exe",
        r"C:\Program Files\Mozilla Firefox\firefox.exe",
        r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
    ],
}

SUPPORTED_WEBSITES: Dict[str, str] = {
    "google": "https://www.google.com",
    "google search": "https://www.google.com",
    "bing": "https://www.bing.com",
    "duckduckgo": "https://duckduckgo.com",
    "youtube": "https://www.youtube.com",
    "whatsapp": "https://web.whatsapp.com",
    "whatsapp web": "https://web.whatsapp.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "gmail": "https://mail.google.com",
    "google drive": "https://drive.google.com",
    "google_drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google maps": "https://maps.google.com",
    "google_maps": "https://maps.google.com",
    "maps": "https://maps.google.com",
    "linkedin": "https://www.linkedin.com",
    "github": "https://github.com",
    "google ai studio": "https://aistudio.google.com",
    "google_ai_studio": "https://aistudio.google.com",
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
        browser: Optional[str] = None,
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

        target_browser = (browser or "chrome").strip().lower()
        if target_browser in _BROWSER_EXECUTABLES:
            return self._open_in_alt_browser(url, target_browser)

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
        return {"success": True, "message": f"Opened {url}.", "url": url, "browser": target_browser}

    def search_web(
        self,
        query: str,
        *,
        search_provider: str = "google",
        browser: Optional[str] = None,
        profile_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        cleaned = (query or "").strip()
        if not cleaned:
            return {"success": False, "message": "Search query cannot be empty."}
        prov = (search_provider or "google").strip().lower()
        template = SEARCH_PROVIDER_URLS.get(prov)
        if not template:
            return {"success": False, "message": f"Unsupported search provider: {search_provider}"}

        encoded = urllib.parse.quote_plus(cleaned)
        url = template.format(q=encoded)
        target_browser = (browser or "chrome").strip().lower()
        if target_browser in _BROWSER_EXECUTABLES:
            res = self._open_in_alt_browser(url, target_browser)
        else:
            domain = urllib.parse.urlparse(url).netloc.lower()
            res = self.profile_manager.open_in_profile(
                url=url,
                profile_name=profile_name,
                website_domain=domain,
            )
            if not res.get("success") and not res.get("needs_selection"):
                webbrowser.open(url)
                res = {"success": True, "url": url}

        if res.get("success"):
            res["message"] = f"Searched {prov.capitalize()} for '{cleaned}'."
            res["query"] = cleaned
            res["search_provider"] = prov
            res["browser"] = target_browser
        return res

    @staticmethod
    def _open_in_alt_browser(url: str, browser_name: str) -> Dict[str, Any]:
        for candidate in _BROWSER_EXECUTABLES.get(browser_name, []):
            p = Path(candidate)
            exe = str(p) if (p.is_absolute() and p.exists()) else shutil.which(candidate)
            if exe:
                subprocess.Popen([exe, url], shell=False)
                return {
                    "success": True,
                    "message": f"Opened {url} in {browser_name.capitalize()}.",
                    "url": url,
                    "browser": browser_name,
                }
        return {
            "success": False,
            "message": f"{browser_name.capitalize()} is not installed or could not be found.",
        }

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
