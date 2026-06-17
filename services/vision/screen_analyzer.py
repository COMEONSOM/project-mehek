# services/vision/screen_analyzer.py

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The openai package is required. Install it with: pip install openai"
    ) from exc


@dataclass
class ScreenAnalysis:
    summary: str
    elements: List[Dict[str, Any]]
    suggested_actions: List[str]
    raw: Dict[str, Any]


class ScreenAnalyzer:
    """
    Analyze screenshots with a vision-capable model.

    This is useful for:
    - reading the current screen
    - identifying buttons/inputs/errors
    - suggesting the next computer action
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4.1-mini",
        base_url: Optional[str] = None,
    ) -> None:
        import os

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_VISION_MODEL", "gpt-4.1-mini")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in your environment or .env file."
            )

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def analyze_image_file(self, image_path: str | Path) -> ScreenAnalysis:
        """
        Analyze a screenshot from disk.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Screenshot not found: {path}")

        image_b64 = self._encode_image(path)
        return self._analyze_base64(image_b64)

    def analyze_image_bytes(self, image_bytes: bytes) -> ScreenAnalysis:
        """
        Analyze raw image bytes.
        """
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        return self._analyze_base64(image_b64)

    def describe_screen(self, image_path: str | Path) -> str:
        """
        Return only a short human-readable summary.
        """
        return self.analyze_image_file(image_path).summary

    def _analyze_base64(self, image_b64: str) -> ScreenAnalysis:
        messages = [
            {
                "role": "system",
                "content": self._system_prompt(),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Analyze this screenshot. "
                            "Return a JSON object with summary, elements, and suggested_actions."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_b64}",
                    },
                ],
            },
        ]

        response = self.client.responses.create(
            model=self.model,
            input=messages,
            response_format={"type": "json_object"},
            max_output_tokens=1200,
        )

        data = self._extract_json(response)
        return ScreenAnalysis(
            summary=str(data.get("summary", "")),
            elements=data.get("elements", []) if isinstance(data.get("elements", []), list) else [],
            suggested_actions=data.get("suggested_actions", [])
            if isinstance(data.get("suggested_actions", []), list)
            else [],
            raw=data,
        )

    @staticmethod
    def _encode_image(path: Path) -> str:
        return base64.b64encode(path.read_bytes()).decode("utf-8")

    @staticmethod
    def _extract_json(response: Any) -> Dict[str, Any]:
        text = getattr(response, "output_text", "") or ""
        if not text:
            output = getattr(response, "output", [])
            if isinstance(output, list):
                chunks: List[str] = []
                for item in output:
                    content = getattr(item, "content", None)
                    if isinstance(content, list):
                        for part in content:
                            part_text = getattr(part, "text", None)
                            if part_text:
                                chunks.append(part_text)
                text = "".join(chunks)

        import json

        try:
            return json.loads(text)
        except Exception:
            return {
                "summary": text.strip(),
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
    """
    Convenience helper for direct use.
    """
    return ScreenAnalyzer().analyze_image_file(image_path)