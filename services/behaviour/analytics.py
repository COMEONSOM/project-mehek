# services/behaviour/analytics.py
"""
Quantitative Behavioural Analytics for Mehek.

Computes measurable performance indicators from BehaviouralCaptureEngine data
and produces periodic analytical summaries without making assumptions from a
single ambiguous interaction.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.behaviour.capture import BehaviouralCaptureEngine


@dataclass
class AnalyticsSummary:
    generated_at: str
    total_interactions: int
    task_success_rate: float
    first_attempt_success_rate: float
    user_correction_rate: float
    action_failure_rate: float
    workflow_reuse_rate: float
    avg_response_time_ms: float
    median_response_time_ms: float
    command_frequency: Dict[str, int] = field(default_factory=dict)
    repeated_workflow_frequency: Dict[str, int] = field(default_factory=dict)
    top_commands: List[Dict[str, Any]] = field(default_factory=list)
    high_correction_intents: List[Dict[str, Any]] = field(default_factory=list)
    slow_execution_paths: List[Dict[str, Any]] = field(default_factory=list)
    frequent_apps: Dict[str, int] = field(default_factory=dict)
    execution_source_counts: Dict[str, int] = field(default_factory=dict)
    fast_path_rate: float = 0.0
    fast_path_success_rate: float = 0.0
    fast_path_avg_latency_ms: float = 0.0
    gemini_tool_success_rate: float = 0.0
    gemini_tool_avg_latency_ms: float = 0.0
    fallback_events_count: int = 0
    explicit_preferences: List[Dict[str, Any]] = field(default_factory=list)
    inferred_patterns: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BehaviouralAnalytics:
    """
    Computes quantitative KPIs and analytical summaries from captured interactions.
    """

    MIN_INFERRED_OBSERVATIONS = 3
    SLOW_THRESHOLD_MS = 3000.0

    def __init__(self, capture: Optional[BehaviouralCaptureEngine] = None) -> None:
        self.capture = capture or BehaviouralCaptureEngine()

    def compute_summary(self, *, limit: int = 1000) -> AnalyticsSummary:
        interactions = self.capture.get_interactions(limit=limit)
        workflows = self.capture.get_workflows(limit=limit)
        preferences = self.capture.get_preferences()

        total = len(interactions)
        if total == 0:
            return AnalyticsSummary(
                generated_at=datetime.now(timezone.utc).isoformat(),
                total_interactions=0,
                task_success_rate=0.0,
                first_attempt_success_rate=0.0,
                user_correction_rate=0.0,
                action_failure_rate=0.0,
                workflow_reuse_rate=0.0,
                avg_response_time_ms=0.0,
                median_response_time_ms=0.0,
                explicit_preferences=[p for p in preferences if p.get("is_explicit") == 1],
            )

        success_count = sum(1 for r in interactions if r.get("status") == "success")
        first_attempt_count = sum(1 for r in interactions if r.get("first_attempt_success") == 1)
        correction_count = sum(1 for r in interactions if r.get("is_correction") == 1)

        action_rows = [r for r in interactions if r.get("action_name")]
        action_failures = sum(1 for r in action_rows if r.get("status") == "failed")
        action_failure_rate = (action_failures / len(action_rows)) if action_rows else 0.0

        response_times = [
            float(r.get("response_time_ms", 0.0))
            for r in interactions
            if float(r.get("response_time_ms", 0.0)) > 0.0
        ]
        avg_rt = (sum(response_times) / len(response_times)) if response_times else 0.0
        med_rt = statistics.median(response_times) if response_times else 0.0

        intent_counter: Counter[str] = Counter()
        intent_corrections: Counter[str] = Counter()
        intent_latencies: Dict[str, List[float]] = {}
        app_counter: Counter[str] = Counter()

        for row in interactions:
            intent = str(row.get("normalized_intent") or "unknown")
            intent_counter[intent] += 1
            if row.get("is_correction") == 1:
                intent_corrections[intent] += 1
            rt = float(row.get("response_time_ms", 0.0))
            if rt > 0:
                intent_latencies.setdefault(intent, []).append(rt)
            app_name = str(row.get("app_name") or "").strip().lower()
            if app_name:
                app_counter[app_name] += 1

        workflow_counter: Counter[str] = Counter(
            str(w.get("workflow_signature", "")) for w in workflows if w.get("workflow_signature")
        )
        repeated_workflows = {sig: cnt for sig, cnt in workflow_counter.items() if cnt >= 2}
        reused_count = sum(1 for w in workflows if w.get("reused") == 1)
        workflow_reuse_rate = (reused_count / len(workflows)) if workflows else 0.0

        top_commands = [
            {"intent": intent, "count": count}
            for intent, count in intent_counter.most_common(10)
        ]

        high_correction_intents = [
            {
                "intent": intent,
                "corrections": corr_count,
                "total": intent_counter[intent],
                "correction_rate": round(corr_count / intent_counter[intent], 3),
            }
            for intent, corr_count in intent_corrections.most_common(10)
            if corr_count >= 2
        ]

        slow_execution_paths = []
        for intent, times in intent_latencies.items():
            avg_path = sum(times) / len(times)
            if avg_path >= self.SLOW_THRESHOLD_MS:
                slow_execution_paths.append(
                    {
                        "intent": intent,
                        "avg_response_time_ms": round(avg_path, 1),
                        "samples": len(times),
                    }
                )
        slow_execution_paths.sort(key=lambda x: x["avg_response_time_ms"], reverse=True)

        source_counter: Counter[str] = Counter()
        fast_rows: List[Dict[str, Any]] = []
        groq_rows: List[Dict[str, Any]] = []
        gemini_tool_rows: List[Dict[str, Any]] = []

        for row in interactions:
            src = str(row.get("execution_source") or "gemini")
            source_counter[src] += 1
            if src in {"oblique_ai", "deterministic_fast_path"}:
                fast_rows.append(row)
            elif src == "groq":
                groq_rows.append(row)
            elif src in {"gemini", "gemini_tool", "gemini_chat"}:
                gemini_tool_rows.append(row)

        fast_path_rate = round(len(fast_rows) / total, 4)
        fast_path_success_rate = (
            round(sum(1 for r in fast_rows if r.get("status") == "success") / len(fast_rows), 4)
            if fast_rows
            else 0.0
        )
        fast_latencies = [float(r.get("execution_time_ms", 0.0)) for r in fast_rows if float(r.get("execution_time_ms", 0.0)) > 0]
        fast_path_avg_latency_ms = round(sum(fast_latencies) / len(fast_latencies), 2) if fast_latencies else 0.0

        gemini_tool_success_rate = (
            round(sum(1 for r in gemini_tool_rows if r.get("status") == "success") / len(gemini_tool_rows), 4)
            if gemini_tool_rows
            else 0.0
        )
        gemini_latencies = [float(r.get("response_time_ms", 0.0)) for r in gemini_tool_rows if float(r.get("response_time_ms", 0.0)) > 0]
        gemini_tool_avg_latency_ms = round(sum(gemini_latencies) / len(gemini_latencies), 2) if gemini_latencies else 0.0
        fallback_events_count = sum(1 for r in interactions if r.get("fallback_used") == 1)

        explicit_prefs = [p for p in preferences if p.get("is_explicit") == 1]
        inferred_patterns = [
            p
            for p in preferences
            if p.get("is_explicit") == 0
            and int(p.get("observations", 0)) >= self.MIN_INFERRED_OBSERVATIONS
        ]

        return AnalyticsSummary(
            generated_at=datetime.now(timezone.utc).isoformat(),
            total_interactions=total,
            task_success_rate=round(success_count / total, 4),
            first_attempt_success_rate=round(first_attempt_count / total, 4),
            user_correction_rate=round(correction_count / total, 4),
            action_failure_rate=round(action_failure_rate, 4),
            workflow_reuse_rate=round(workflow_reuse_rate, 4),
            avg_response_time_ms=round(avg_rt, 2),
            median_response_time_ms=round(med_rt, 2),
            command_frequency=dict(intent_counter),
            repeated_workflow_frequency=repeated_workflows,
            top_commands=top_commands,
            high_correction_intents=high_correction_intents,
            slow_execution_paths=slow_execution_paths,
            frequent_apps=dict(app_counter),
            execution_source_counts=dict(source_counter),
            fast_path_rate=fast_path_rate,
            fast_path_success_rate=fast_path_success_rate,
            fast_path_avg_latency_ms=fast_path_avg_latency_ms,
            gemini_tool_success_rate=gemini_tool_success_rate,
            gemini_tool_avg_latency_ms=gemini_tool_avg_latency_ms,
            fallback_events_count=fallback_events_count,
            explicit_preferences=explicit_prefs,
            inferred_patterns=inferred_patterns,
        )

    def export_metrics(self, output_path: str | Path) -> AnalyticsSummary:
        summary = self.compute_summary()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        return summary
