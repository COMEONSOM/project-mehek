# services/automation/browser.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "playwright is required. Install it with: pip install playwright"
    ) from exc


@dataclass
class BrowserActionResult:
    success: bool
    message: str
    data: Dict[str, Any]


class BrowserAutomation:
    """
    Simple browser automation wrapper around Playwright.

    Use this for:
    - opening websites
    - clicking elements
    - typing text
    - reading page content
    - taking screenshots
    """

    def __init__(self, headless: bool = False, slow_mo: int = 0) -> None:
        self.headless = headless
        self.slow_mo = slow_mo
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None

    def start(self) -> None:
        """
        Launch browser if not already running.
        """
        if self._browser and self._context and self._page:
            return

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=self.headless,
            slow_mo=self.slow_mo,
        )
        self._context = self._browser.new_context()
        self._page = self._context.new_page()

    def stop(self) -> None:
        """
        Close browser and release resources.
        """
        try:
            if self._context:
                self._context.close()
        finally:
            try:
                if self._browser:
                    self._browser.close()
            finally:
                if self._playwright:
                    self._playwright.stop()

        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None

    @property
    def page(self) -> Page:
        if not self._page:
            self.start()
        assert self._page is not None
        return self._page

    def open_url(self, url: str) -> BrowserActionResult:
        """
        Navigate to a URL.
        """
        try:
            self.page.goto(url, wait_until="domcontentloaded")
            return BrowserActionResult(
                success=True,
                message=f"Opened {url}",
                data={"url": url, "title": self.page.title() if self.page else ""},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={"url": url},
            )

    def click(self, selector: str) -> BrowserActionResult:
        """
        Click an element using a CSS selector.
        """
        try:
            self.page.click(selector)
            return BrowserActionResult(
                success=True,
                message=f"Clicked {selector}",
                data={"selector": selector},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={"selector": selector},
            )

    def type_text(self, selector: str, text: str, clear: bool = True) -> BrowserActionResult:
        """
        Type text into an input or textarea.
        """
        try:
            if clear:
                self.page.fill(selector, text)
            else:
                self.page.click(selector)
                self.page.keyboard.type(text)

            return BrowserActionResult(
                success=True,
                message=f"Typed text into {selector}",
                data={"selector": selector, "text": text},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={"selector": selector, "text": text},
            )

    def press_key(self, key: str) -> BrowserActionResult:
        """
        Press a keyboard key.
        """
        try:
            self.page.keyboard.press(key)
            return BrowserActionResult(
                success=True,
                message=f"Pressed {key}",
                data={"key": key},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={"key": key},
            )

    def get_text(self, selector: str) -> BrowserActionResult:
        """
        Read text from an element.
        """
        try:
            text = self.page.locator(selector).inner_text()
            return BrowserActionResult(
                success=True,
                message="Text extracted",
                data={"selector": selector, "text": text},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={"selector": selector},
            )

    def get_page_text(self) -> BrowserActionResult:
        """
        Extract visible page text.
        """
        try:
            text = self.page.locator("body").inner_text()
            return BrowserActionResult(
                success=True,
                message="Page text extracted",
                data={"text": text},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={},
            )

    def screenshot(self, path: str | Path = "data/screenshots/browser.png") -> BrowserActionResult:
        """
        Capture a browser screenshot.
        """
        try:
            output = Path(path)
            output.parent.mkdir(parents=True, exist_ok=True)
            self.page.screenshot(path=str(output), full_page=True)
            return BrowserActionResult(
                success=True,
                message="Screenshot saved",
                data={"path": str(output)},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={"path": str(path)},
            )

    def run_script(self, script: str) -> BrowserActionResult:
        """
        Execute JavaScript in the current page context.
        """
        try:
            result = self.page.evaluate(script)
            return BrowserActionResult(
                success=True,
                message="Script executed",
                data={"result": result},
            )
        except Exception as exc:
            return BrowserActionResult(
                success=False,
                message=str(exc),
                data={"script": script},
            )

    def current_url(self) -> str:
        return self.page.url

    def current_title(self) -> str:
        try:
            return self.page.title()
        except Exception:
            return ""


def create_browser(headless: bool = False) -> BrowserAutomation:
    """
    Convenience factory.
    """
    return BrowserAutomation(headless=headless)