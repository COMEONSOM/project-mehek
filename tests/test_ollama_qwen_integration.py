"""Unit tests for LocalAIProvider, Ollama/Qwen integration, and Private Mode routing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from configs.settings import settings
from core.orchestrator import Mehek
from services.automation.commands import CommandStatus
from services.ai.operating_mode import OperatingModeManager
from services.ai.provider import (
    AIProviderManager,
    LocalAIProvider,
    OllamaResponseError,
    OllamaTimeoutError,
    OllamaUnavailableError,
    _normalize_ollama_base_url,
)


def _mock_response(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_base_url_normalization_prevents_duplicate_paths():
    assert _normalize_ollama_base_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert _normalize_ollama_base_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert _normalize_ollama_base_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434"
    assert _normalize_ollama_base_url("http://127.0.0.1:11434/api") == "http://127.0.0.1:11434"


def test_native_request_payload_and_thinking_exclusion(monkeypatch):
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.2")
    monkeypatch.setenv("OLLAMA_CONTEXT", "8192")
    provider = LocalAIProvider(base_url="http://127.0.0.1:11434", model="qwen3:8b")

    tags_resp = _mock_response(200, {"models": [{"name": "qwen3:8b"}, {"name": "qwen3.5:2b"}]})
    chat_resp = _mock_response(
        200,
        {
            "model": "qwen3:8b",
            "message": {
                "role": "assistant",
                "content": "LOCAL_OLLAMA_OK",
                "thinking": "internal chain of thought that must never be exposed",
            },
            "done": True,
            "done_reason": "stop",
        },
    )

    with patch("services.ai.provider.httpx.get", return_value=tags_resp), patch(
        "services.ai.provider.httpx.post", return_value=chat_resp
    ) as mock_post:
        turn = provider.generate_with_tools([{"role": "user", "content": "Reply LOCAL_OLLAMA_OK"}])

    assert turn.text == "LOCAL_OLLAMA_OK"
    assert "internal chain of thought" not in turn.text
    assert turn.model == "qwen3:8b"
    assert provider.state == LocalAIProvider.STATE_INFERENCE_COMPLETED

    called_url = mock_post.call_args.args[0]
    called_json = mock_post.call_args.kwargs["json"]
    assert called_url == "http://127.0.0.1:11434/api/chat"
    assert called_json["stream"] is False
    assert called_json["options"]["temperature"] == pytest.approx(0.2)
    assert called_json["options"]["num_ctx"] == 8192


def test_native_response_incomplete_done_false_raises_response_error():
    with pytest.raises(OllamaResponseError, match="incomplete"):
        LocalAIProvider._parse_native_response(
            {
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": "partial"},
                "done": False,
            }
        )


def test_openai_compatible_response_parsing():
    content, calls = LocalAIProvider._parse_openai_response(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "OPENAI_COMPAT_OK",
                    }
                }
            ]
        }
    )
    assert content == "OPENAI_COMPAT_OK"
    assert calls == []


def test_lightweight_readiness_falls_back_to_v1_models():
    provider = LocalAIProvider(base_url="http://127.0.0.1:11434", model="qwen3:8b")
    tags_err = _mock_response(404, {})
    v1_ok = _mock_response(200, {"data": [{"id": "qwen3:8b"}, {"id": "qwen3.5:2b"}]})

    with patch("services.ai.provider.httpx.get", side_effect=[tags_err, v1_ok]):
        assert provider.is_available() is True
        assert provider.server_ready is True
        assert provider.model_available is True
        assert provider.state == LocalAIProvider.STATE_MODEL_AVAILABLE


def test_timeout_policies_and_timeout_error_distinction():
    provider = LocalAIProvider(base_url="http://127.0.0.1:11434", model="qwen3:8b")
    assert provider.connect_timeout_seconds <= 10.0
    assert provider.health_timeout_seconds <= 5.0
    assert 120.0 <= provider.timeout_seconds <= 180.0

    tags_resp = _mock_response(200, {"models": [{"name": "qwen3:8b"}]})
    with patch("services.ai.provider.httpx.get", return_value=tags_resp), patch(
        "services.ai.provider.httpx.post", side_effect=httpx.ReadTimeout("timed out")
    ):
        with pytest.raises(OllamaTimeoutError, match="timed out"):
            provider.generate_with_tools([{"role": "user", "content": "hi"}])
    assert provider.state == LocalAIProvider.STATE_INFERENCE_FAILED


def test_private_mode_reports_timeout_accurately_without_calling_cloud(tmp_path: Path):
    mode_mgr = OperatingModeManager(storage_path=tmp_path / "mode.json")
    mode_mgr.set_mode("private")

    groq = MagicMock()
    gemini = MagicMock()
    ollama = MagicMock(spec=LocalAIProvider)
    ollama.name = "ollama"
    ollama.model = "qwen3:8b"
    ollama.is_available.return_value = True
    ollama.generate_with_tools.side_effect = OllamaTimeoutError("Local inference timed out after 150s.")

    mgr = AIProviderManager(groq=groq, primary=gemini, fallback=ollama, mode_manager=mode_mgr)
    statuses = []
    res = mgr.generate_with_tools(
        [{"role": "user", "content": "Explain quantum computing"}],
        status_callback=lambda p, s, m: statuses.append((p, s, m)),
    )

    assert res.provider_used == "none"
    assert "timed out" in res.user_error.lower()
    assert ("ollama", "timeout", "Ollama / qwen3:8b — Local inference timed out") in statuses
    groq.generate_with_tools.assert_not_called()
    gemini.generate_with_tools.assert_not_called()


def test_orchestrator_tool_followup_in_private_mode_uses_ollama_not_gemini(tmp_path: Path):
    mode_mgr = OperatingModeManager(storage_path=tmp_path / "mode.json")
    mode_mgr.set_mode("private")

    mock_llm = MagicMock()
    mock_groq = MagicMock()
    mock_ollama = MagicMock(spec=LocalAIProvider)
    mock_ollama.name = "ollama"
    mock_ollama.model = "qwen3:8b"
    mock_ollama.is_available.return_value = True
    mock_ollama.chat.return_value = "Local summary from Qwen."

    mgr = AIProviderManager(
        groq=mock_groq,
        primary=MagicMock(client=mock_llm, is_available=lambda: True),
        fallback=mock_ollama,
        mode_manager=mode_mgr,
    )
    mehek = Mehek(llm=mock_llm, groq=mock_groq, provider_manager=mgr)

    fake_res = SimpleNamespace(
        status=CommandStatus.SUCCESS,
        message="Raw tool output",
        data={"items": [1, 2]},
        needs_followup_reasoning=True,
    )
    mehek.registry.execute = MagicMock(return_value=fake_res)

    reply = mehek._handle_function_calls(
        user_text="summarize",
        messages=[{"role": "user", "content": "summarize"}],
        calls=[SimpleNamespace(name="dummy_tool", args={}, call_id="1")],
        turn_start=0.0,
        speak=False,
        confirm_callback=None,
        execution_source="ollama",
    )

    assert reply == "Local summary from Qwen."
    mock_ollama.chat.assert_called_once()
    mock_llm.chat.assert_not_called()
    mock_llm.continue_with_tool_results.assert_not_called()


def test_settings_preserves_env_ollama_configuration(monkeypatch):
    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    monkeypatch.setenv("LOCAL_FALLBACK_ENABLED", "true")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.2")
    monkeypatch.setenv("OLLAMA_CONTEXT", "8192")

    assert settings.ollama_enabled is True
    assert settings.local_fallback_enabled is True
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "qwen3:8b"
    assert settings.ollama_temperature == pytest.approx(0.2)
    assert settings.ollama_context == 8192
