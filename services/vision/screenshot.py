# services/vision/screenshot.py

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from configs.settings import settings

try:
    import pyautogui
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "pyautogui is required. Install it with: pip install pyautogui"
    ) from exc


@dataclass
class ScreenshotConfig:
    """
    Configuration for screen capture.
    """

    output_dir: Optional[Path] = None
    default_prefix: str = "screen"

    def __post_init__(self) -> None:
        if self.output_dir is None:
            self.output_dir = settings.screenshots_dir


class ScreenshotService:
    """
    Small screenshot helper for Mehek.

    Use this to:
    - capture the full screen
    - capture on demand before vision analysis
    - save screenshots for debugging
    """

    def __init__(self, config: Optional[ScreenshotConfig] = None) -> None:
        self.config = config or ScreenshotConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def capture_fullscreen(self, filename: Optional[str] = None) -> Path:
        """
        Capture the entire primary screen and save it to disk.
        """
        if filename is None:
            filename = self._generate_filename()

        output_path = self.config.output_dir / filename
        screenshot = pyautogui.screenshot()
        screenshot.save(output_path)
        return output_path

    def capture_region(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        filename: Optional[str] = None,
    ) -> Path:
        """
        Capture a specific region of the screen.
        """
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be greater than zero")

        if filename is None:
            filename = self._generate_filename(prefix="region")

        output_path = self.config.output_dir / filename
        screenshot = pyautogui.screenshot(region=(left, top, width, height))
        screenshot.save(output_path)
        return output_path

    def capture_to_bytes(self) -> bytes:
        """
        Capture the screen and return raw PNG bytes.
        Useful for passing directly into vision APIs.
        """
        from io import BytesIO

        screenshot = pyautogui.screenshot()
        buffer = BytesIO()
        screenshot.save(buffer, format="PNG")
        return buffer.getvalue()

    def get_screen_size(self) -> tuple[int, int]:
        """
        Return the size of the primary display.
        """
        size = pyautogui.size()
        return int(size.width), int(size.height)

    def _generate_filename(self, prefix: Optional[str] = None) -> str:
        """
        Generate a timestamped filename.
        """
        prefix = prefix or self.config.default_prefix
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{prefix}_{timestamp}.png"


def capture_screen() -> Path:
    """
    Convenience helper for one-off usage.
    """
    return ScreenshotService().capture_fullscreen()