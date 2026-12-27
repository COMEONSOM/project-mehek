# services/vision/screen_analyzer.py

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from configs.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ScreenAnalysis:
    summary: str
    elements: List[Dict[str, Any]]
    suggested_actions: List[str]
    raw: Dict[str, Any]


class ScreenAnalyzer:
    """
    Analyze screenshots using Google Gemini multimodal vision.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = (api_key or settings.gemini_api_key).strip()
        self.model = (model or settings.gemini_vision_model).strip()

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Set it in your environment or .env file."
            )

        timeout_ms = max(1000, int(settings.gemini_timeout_seconds * 1000))
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def analyze_image_file(self, image_path: str | Path) -> ScreenAnalysis:
        """Analyze a screenshot from disk."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Screenshot not found: {path}")

        mime_type = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        return self.analyze_image_bytes(path.read_bytes(), mime_type=mime_type)

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
    ) -> ScreenAnalysis:
        """Analyze raw image bytes."""
        prompt = (
            "Analyze this screenshot. "
            "Return a JSON object with summary, elements, and suggested_actions."
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            ],
            config=types.GenerateContentConfig(
                system_instruction=self._system_prompt(),
                response_mime_type="application/json",
                max_output_tokens=settings.gemini_max_tokens,
            ),
        )

        data = self._extract_json(response)
        elements = data.get("elements", [])
        suggested_actions = data.get("suggested_actions", [])
        return ScreenAnalysis(
            summary=str(data.get("summary", "")),
            elements=elements if isinstance(elements, list) else [],
            suggested_actions=suggested_actions if isinstance(suggested_actions, list) else [],
            raw=data,
        )

    def describe_screen(self, image_path: str | Path) -> str:
        """Return only a short human-readable summary."""
        return self.analyze_image_file(image_path).summary

    @staticmethod
    def _extract_json(response: Any) -> Dict[str, Any]:
        text = (getattr(response, "text", None) or "").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return {
            "summary": text,
            "elements": [],
            "suggested_actions": [],
        }

    @staticmethod
    def _system_prompt() -> str:
        return """
You are a desktop vision assistant for a personal AI.

Your job:
- identify what is visible on the screen
- note important UI elements
- detect errors, dialogs, buttons, inputs, menus, and text areas
- suggest practical next actions

Return valid JSON with this exact shape:
{
  "summary": "brief description of the screen",
  "elements": [
    {
      "type": "button|input|menu|text|dialog|error|icon|window|other",
      "label": "visible label or description",
      "confidence": 0.0
    }
  ],
  "suggested_actions": [
    "short action suggestion"
  ]
}

Rules:
- Keep the summary short and useful.
- Only include elements you can reasonably identify.
- Do not invent details.
- If the screen shows an error, describe it clearly.
- Suggest actions that help a user continue the task.
""".strip()


def analyze_screen(image_path: str | Path) -> ScreenAnalysis:
    """Convenience helper for direct use."""
    return ScreenAnalyzer().analyze_image_file(image_path)
