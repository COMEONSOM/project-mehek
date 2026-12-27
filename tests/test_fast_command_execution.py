from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from core.orchestrator import Mehek
from services.ai.llm import GeminiTurnResult, LLMClient, ToolCall
from services.automation import desktop
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus, build_default_registry
from services.automation.fast_commands import FastCommandMatcher
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine


def _make_mehek(
    tmp_path: Path,
    *,
    llm: LLMClient,
    registry: CommandRegistry,
) -> tuple[Mehek, BehaviouralCaptureEngine, BehaviouralAnalytics]:
    capture = BehaviouralCaptureEngine(tmp_path / "behaviour.db")
    analytics = BehaviouralAnalytics(capture)
    personalization = PersonalizationEngine(
        tmp_path / "personalization",
        capture=capture,
        analytics=analytics,
    )
    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        registry=registry,
        capture=capture,
        analytics=analytics,
        personalization=personalization,
    )
    return mehek, capture, analytics


def test_search_google_for_linear_programming_without_gemini(tmp_path: Path) -> None:
    captured_queries: list[str] = []
    registry = build_default_registry()
    registry.register(
        "search_google",
        lambda args: (
            captured_queries.append(args["query"])
            or CommandResult(
                status=CommandStatus.SUCCESS,
                message=f"Searched Google for '{args['query']}'.",
                data={"query": args["query"]},
            )
        ),
        description="Search Google",
        parameters_schema={
            "type": "OBJECT",
            "properties": {"query": {"type": "STRING"}},
            "required": ["query"],
        },
    )

    llm = MagicMock(spec=LLMClient)
    mehek, capture, analytics = _make_mehek(tmp_path, llm=llm, registry=registry)

    reply = mehek.think("Search Google for Linear Programming", speak=False)

    assert "Linear Programming" in reply
    assert captured_queries == ["Linear Programming"]
    llm.generate_with_tools.assert_not_called()
    llm.chat.assert_not_called()

    rows = capture.get_interactions()
    assert len(rows) == 1
    assert rows[0]["execution_source"] == "deterministic_fast_path"
    assert rows[0]["action_name"] == "search_google"

    summary = analytics.compute_summary()
    assert summary.execution_source_counts.get("deterministic_fast_path") == 1
    assert summary.fast_path_rate == 1.0
    assert summary.fast_path_success_rate == 1.0


def test_open_chrome_without_calling_gemini(tmp_path: Path) -> None:
    called: list[str] = []
    registry = build_default_registry()
    registry.register(
        "open_chrome",
        lambda args: (
            called.append("open_chrome")
            or CommandResult(status=CommandStatus.SUCCESS, message="Opened Chrome.", data={})
        ),
        description="Open Chrome",
    )

    llm = MagicMock(spec=LLMClient)
    mehek, capture, _ = _make_mehek(tmp_path, llm=llm, registry=registry)

    reply = mehek.think("Open Chrome", speak=False)

    assert reply == "Opened Chrome."
    assert called == ["open_chrome"]
    llm.generate_with_tools.assert_not_called()
    llm.chat.assert_not_called()
    assert capture.get_interactions()[0]["execution_source"] == "deterministic_fast_path"


def test_google_search_query_parameters_are_url_encoded() -> None:
    with patch("services.automation.desktop.open_chrome") as mock_open:
        mock_open.return_value = {"success": True, "message": "Opened Chrome."}
        result = desktop.search_google("Linear Programming & C++")

    assert result["success"] is True
    mock_open.assert_called_once_with(
        "https://www.google.com/search?q=Linear+Programming+%26+C%2B%2B"
    )


def test_open_youtube_and_downloads_folder_fast_paths(tmp_path: Path) -> None:
    executed: list[tuple[str, dict]] = []
    registry = build_default_registry()
    registry.register(
        "open_website",
        lambda args: (
            executed.append(("open_website", args))
            or CommandResult(status=CommandStatus.SUCCESS, message=f"Opened {args['url']}.", data=args)
        ),
        parameters_schema={"type": "OBJECT", "properties": {"url": {"type": "STRING"}}, "required": ["url"]},
    )
    registry.register(
        "open_folder",
        lambda args: (
            executed.append(("open_folder", args))
            or CommandResult(status=CommandStatus.SUCCESS, message=f"Opened folder {args['folder']}.", data=args)
        ),
        parameters_schema={"type": "OBJECT", "properties": {"folder": {"type": "STRING"}}, "required": ["folder"]},
    )

    llm = MagicMock(spec=LLMClient)
    mehek, _, _ = _make_mehek(tmp_path, llm=llm, registry=registry)

    r1 = mehek.think("Open YouTube", speak=False)
    r2 = mehek.think("Open my Downloads folder", speak=False)

    assert "https://www.youtube.com" in r1
    assert "downloads" in r2.lower()
    assert executed == [
        ("open_website", {"url": "https://www.youtube.com"}),
        ("open_folder", {"folder": "downloads"}),
    ]
    llm.generate_with_tools.assert_not_called()


def test_ambiguous_commands_fall_back_to_gemini_and_analytics_distinguish_sources(
    tmp_path: Path,
) -> None:
    matcher = FastCommandMatcher()
    assert matcher.match("Open Chrome and search for Python") is None
    assert matcher.match("Tell me about Linear Programming") is None
    assert matcher.match("Could you maybe open something for me?") is None
    assert matcher.match("Delete my Downloads folder") is None

    registry = build_default_registry()
    registry.register(
        "open_chrome",
        lambda args: CommandResult(status=CommandStatus.SUCCESS, message="Opened Chrome.", data={}),
    )

    llm = MagicMock(spec=LLMClient)
    llm.generate_with_tools.return_value = GeminiTurnResult(
        function_calls=[ToolCall(name="open_chrome", args={})],
        latency_ms=80.0,
    )

    mehek, capture, analytics = _make_mehek(tmp_path, llm=llm, registry=registry)

    # 1. Fast-path command
    mehek.think("Open Chrome", speak=False)
    llm.generate_with_tools.assert_not_called()

    # 2. Ambiguous/multi-step command -> falls back to Gemini
    mehek.think("Open Chrome and also check my notes", speak=False)
    llm.generate_with_tools.assert_called_once()

    summary = analytics.compute_summary()
    assert summary.execution_source_counts == {
        "deterministic_fast_path": 1,
        "gemini_tool": 1,
    }
    assert summary.fast_path_rate == 0.5


def test_fast_path_preserves_validation_and_confirmation_checks(tmp_path: Path) -> None:
    # Even if a fast matcher were pointed at a risky or invalid action,
    # CommandRegistry validation & confirmation gates remain enforced.
    registry = build_default_registry()
    target = tmp_path / "important.txt"
    target.write_text("keep me", encoding="utf-8")

    class CustomMatcher(FastCommandMatcher):
        def match(self, text: str):
            from services.automation.fast_commands import FastCommandMatch

            if text == "remove test file":
                return FastCommandMatch("delete_file", {"file_path": str(target)})
            return super().match(text)

    llm = MagicMock(spec=LLMClient)
    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    personalization = PersonalizationEngine(tmp_path / "p", capture=capture)
    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        registry=registry,
        fast_matcher=CustomMatcher(),
        capture=capture,
        personalization=personalization,
    )

    # Deny confirmation
    reply = mehek.think("remove test file", speak=False, confirm_callback=lambda name, args: False)
    assert "Cancelled" in reply
    assert target.exists()
    llm.generate_with_tools.assert_not_called()


def test_find_latest_pdf_and_aliases_execute_locally_without_gemini(tmp_path: Path) -> None:
    import os
    import time

    downloads = tmp_path / "Downloads"
    documents = tmp_path / "Documents"
    desktop = tmp_path / "Desktop"
    downloads.mkdir()
    documents.mkdir()
    desktop.mkdir()

    older_pdf = documents / "older_notes.pdf"
    older_pdf.write_bytes(b"%PDF-1.4 older")
    newer_pdf = downloads / "latest_report.pdf"
    newer_pdf.write_bytes(b"%PDF-1.4 newer")

    # Explicitly set mtimes so newer_pdf is strictly newer
    now = time.time()
    os.utime(older_pdf, (now - 3600, now - 3600))
    os.utime(newer_pdf, (now - 10, now - 10))

    matcher = FastCommandMatcher()
    for phrase in (
        "Find my latest PDF",
        "Find latest PDF",
        "Find recent PDFs",
        "Search my PDF files",
        "Find my latest document",
        "Show my recent files",
        "Find my documents",
    ):
        assert matcher.match(phrase) is not None, f"Expected fast match for: {phrase}"

    with patch.dict(
        "services.automation.file_manager._KNOWN_FOLDERS",
        {"downloads": downloads, "documents": documents, "desktop": desktop},
    ):
        registry = build_default_registry()
        llm = MagicMock(spec=LLMClient)
        mehek, capture, _ = _make_mehek(tmp_path, llm=llm, registry=registry)

        reply = mehek.think("Find my latest PDF", speak=False)

    assert "latest_report.pdf" in reply
    assert str(newer_pdf) in reply
    assert "Modified:" in reply
    llm.generate_with_tools.assert_not_called()
    llm.chat.assert_not_called()

    rows = capture.get_interactions()
    assert rows[0]["execution_source"] == "deterministic_fast_path"
    assert rows[0]["action_name"] == "search_pdfs"


def test_find_pdf_in_downloads_restricts_directory_and_handles_empty(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    documents = tmp_path / "Documents"
    desktop = tmp_path / "Desktop"
    downloads.mkdir()
    documents.mkdir()
    desktop.mkdir()

    # Put a PDF only in Documents (NOT in Downloads)
    (documents / "doc_only.pdf").write_bytes(b"%PDF-1.4")

    with patch.dict(
        "services.automation.file_manager._KNOWN_FOLDERS",
        {"downloads": downloads, "documents": documents, "desktop": desktop},
    ):
        registry = build_default_registry()
        llm = MagicMock(spec=LLMClient)
        mehek, capture, _ = _make_mehek(tmp_path, llm=llm, registry=registry)

        # Should NOT return doc_only.pdf because search is restricted to Downloads
        reply_empty = mehek.think("Find PDF in Downloads", speak=False)
        assert "No matching PDF files were found in downloads" in reply_empty
        llm.generate_with_tools.assert_not_called()

        # Now add a PDF in Downloads and verify it is found
        dl_pdf = downloads / "assignment.pdf"
        dl_pdf.write_bytes(b"%PDF-1.4")
        reply_found = mehek.think("Find PDF in Downloads", speak=False)
        assert "assignment.pdf" in reply_found
        llm.generate_with_tools.assert_not_called()
        assert capture.get_interactions()[0]["execution_source"] == "deterministic_fast_path"
