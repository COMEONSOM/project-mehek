# services/behaviour/personalization.py
"""
Continuous Personalization & Feedback-Driven Optimization System.

Implements the controlled learning cycle:
INTERACTION -> BEHAVIOURAL CAPTURE -> QUANTITATIVE ANALYSIS ->
IMPROVEMENT PROPOSALS -> EVALUATION -> USER APPROVAL -> CONFIGURATION UPDATE
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs.settings import settings
from services.behaviour.analytics import AnalyticsSummary, BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine


@dataclass
class ImprovementProposal:
    proposal_id: str
    category: str  # workflow | alias | prompt | routing | performance
    title: str
    description: str
    rationale: str
    payload: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"  # pending | approved | rejected
    auto_applicable: bool = False
    created_at: str = ""
    reviewed_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PersonalizationEngine:
    """
    Maintains structured personalization files and manages controlled
    improvement proposals requiring explicit user approval for impactful changes.
    """

    def __init__(
        self,
        base_dir: Optional[str | Path] = None,
        capture: Optional[BehaviouralCaptureEngine] = None,
        analytics: Optional[BehaviouralAnalytics] = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir else settings.personalization_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.capture = capture or BehaviouralCaptureEngine()
        self.analytics = analytics or BehaviouralAnalytics(self.capture)

        self.workflows_path = self.base_dir / "workflow_library.json"
        self.metrics_path = self.base_dir / "performance_metrics.json"
        self.prompts_path = self.base_dir / "system_prompts.json"
        self.eval_dataset_path = self.base_dir / "evaluation_dataset.json"
        self.proposals_path = self.base_dir / "improvement_proposals.json"
        self.aliases_path = self.base_dir / "aliases.json"

        self._ensure_files()

    def _ensure_files(self) -> None:
        defaults: List[tuple[Path, Any]] = [
            (self.workflows_path, {"workflows": {}}),
            (self.metrics_path, {}),
            (self.prompts_path, {"base_extensions": [], "updated_at": ""}),
            (self.eval_dataset_path, {"cases": []}),
            (self.proposals_path, {"proposals": []}),
            (self.aliases_path, {"aliases": {}}),
        ]
        for path, default_payload in defaults:
            if not path.exists():
                self._write_json(path, default_payload)

    # ------------------------------------------------------------------ #
    # Controlled Learning Cycle                                          #
    # ------------------------------------------------------------------ #

    def run_analysis_cycle(self) -> List[ImprovementProposal]:
        """
        Analyze captured behaviour, update metrics, and generate structured
        improvement proposals (without auto-applying risky changes).
        """
        summary = self.analytics.export_metrics(self.metrics_path)
        existing = self.list_proposals()
        existing_titles = {p.title for p in existing if p.status in {"pending", "approved"}}
        new_proposals: List[ImprovementProposal] = []

        # 1. Repeated workflow automation proposals
        for signature, count in summary.repeated_workflow_frequency.items():
            title = f"Save repeated workflow: {signature}"
            if title in existing_titles:
                continue
            steps = [s.strip() for s in signature.split("->") if s.strip()]
            new_proposals.append(
                ImprovementProposal(
                    proposal_id=uuid.uuid4().hex[:10],
                    category="workflow",
                    title=title,
                    description=f"Create a reusable shortcut workflow for '{signature}'.",
                    rationale=f"Observed {count} times in recent sessions.",
                    payload={"signature": signature, "steps": steps, "count": count},
                    status="pending",
                    auto_applicable=False,
                    created_at=self._now_iso(),
                )
            )

        # 2. Frequent command alias proposals
        for item in summary.top_commands:
            intent = str(item.get("intent", ""))
            count = int(item.get("count", 0))
            if count >= 5 and intent not in {"empty", "unknown"}:
                title = f"Add quick alias for '{intent}'"
                if title in existing_titles:
                    continue
                new_proposals.append(
                    ImprovementProposal(
                        proposal_id=uuid.uuid4().hex[:10],
                        category="alias",
                        title=title,
                        description=f"Register a personalized shortcut alias for frequent intent '{intent}'.",
                        rationale=f"Executed {count} times.",
                        payload={"intent": intent, "count": count},
                        status="pending",
                        auto_applicable=False,
                        created_at=self._now_iso(),
                    )
                )

        # 3. Prompt / interpretation improvement proposals for high-correction intents
        for item in summary.high_correction_intents:
            intent = str(item.get("intent", ""))
            rate = float(item.get("correction_rate", 0.0))
            title = f"Refine prompt guidance for '{intent}'"
            if title in existing_titles:
                continue
            new_proposals.append(
                ImprovementProposal(
                    proposal_id=uuid.uuid4().hex[:10],
                    category="prompt",
                    title=title,
                    description=f"Add clarifying instruction to system prompt for '{intent}'.",
                    rationale=f"Correction rate is {rate:.0%} across {item.get('total')} runs.",
                    payload={
                        "intent": intent,
                        "extension": f"When the user mentions '{intent.replace('_', ' ')}', confirm ambiguous parameters briefly before acting.",
                    },
                    status="pending",
                    auto_applicable=False,
                    created_at=self._now_iso(),
                )
            )

        # 4. Performance optimization proposals for slow paths
        for item in summary.slow_execution_paths:
            intent = str(item.get("intent", ""))
            avg_ms = float(item.get("avg_response_time_ms", 0.0))
            title = f"Optimize slow path for '{intent}'"
            if title in existing_titles:
                continue
            new_proposals.append(
                ImprovementProposal(
                    proposal_id=uuid.uuid4().hex[:10],
                    category="performance",
                    title=title,
                    description=f"Review caching or direct action routing for '{intent}'.",
                    rationale=f"Average response time is {avg_ms:.0f} ms.",
                    payload=item,
                    status="pending",
                    auto_applicable=False,
                    created_at=self._now_iso(),
                )
            )

        if new_proposals:
            all_proposals = [p.to_dict() for p in existing] + [p.to_dict() for p in new_proposals]
            self._write_json(self.proposals_path, {"proposals": all_proposals})

        self._update_evaluation_dataset(summary)
        return new_proposals

    def propose_custom_workflow(
        self,
        *,
        trigger: str,
        steps: List[Dict[str, Any]],
        rationale: str = "User-defined natural-language workflow",
    ) -> ImprovementProposal:
        """
        Create a pending custom workflow proposal (requires explicit user approval
        before activation).
        """
        clean_trigger = " ".join((trigger or "").strip().lower().split())
        proposal = ImprovementProposal(
            proposal_id=uuid.uuid4().hex[:10],
            category="workflow",
            title=f"Custom workflow: {clean_trigger}",
            description=f"When user says '{clean_trigger}', run {len(steps)} step(s).",
            rationale=rationale,
            payload={"trigger": clean_trigger, "signature": clean_trigger, "steps": steps},
            status="pending",
            auto_applicable=False,
            created_at=self._now_iso(),
        )
        existing = self.list_proposals()
        all_proposals = [p.to_dict() for p in existing] + [proposal.to_dict()]
        self._write_json(self.proposals_path, {"proposals": all_proposals})
        return proposal

    def propose_learned_alias(
        self,
        *,
        alias_phrase: str,
        target_entity: str,
        observations: int,
    ) -> ImprovementProposal:
        """Create an approval-gated proposal to add a consistently used typo/alias."""
        clean_alias = " ".join((alias_phrase or "").strip().lower().split())
        proposal = ImprovementProposal(
            proposal_id=uuid.uuid4().hex[:10],
            category="alias",
            title=f"Learn alias '{clean_alias}' -> {target_entity}",
            description=f"Add '{clean_alias}' as a permanent alias for '{target_entity}'.",
            rationale=f"Resolved consistently to '{target_entity}' across {observations} interactions.",
            payload={"alias": clean_alias, "entity": target_entity, "intent": target_entity},
            status="pending",
            auto_applicable=False,
            created_at=self._now_iso(),
        )
        existing = self.list_proposals()
        if any(p.title == proposal.title and p.status in {"pending", "approved"} for p in existing):
            return next(p for p in existing if p.title == proposal.title)
        all_proposals = [p.to_dict() for p in existing] + [proposal.to_dict()]
        self._write_json(self.proposals_path, {"proposals": all_proposals})
        return proposal

    def list_proposals(self, *, status: Optional[str] = None) -> List[ImprovementProposal]:
        data = self._read_json(self.proposals_path, {"proposals": []})
        items = [ImprovementProposal(**p) for p in data.get("proposals", [])]
        if status:
            return [p for p in items if p.status == status]
        return items

    def approve_proposal(self, proposal_id: str) -> Optional[ImprovementProposal]:
        """Approve a proposal and apply its configuration update safely."""
        proposals = self.list_proposals()
        target: Optional[ImprovementProposal] = None
        for p in proposals:
            if p.proposal_id == proposal_id:
                p.status = "approved"
                p.reviewed_at = self._now_iso()
                target = p
                break

        if target is None:
            return None

        self._apply_approved_proposal(target)
        self._write_json(self.proposals_path, {"proposals": [p.to_dict() for p in proposals]})
        return target

    def reject_proposal(self, proposal_id: str) -> Optional[ImprovementProposal]:
        proposals = self.list_proposals()
        target: Optional[ImprovementProposal] = None
        for p in proposals:
            if p.proposal_id == proposal_id:
                p.status = "rejected"
                p.reviewed_at = self._now_iso()
                target = p
                break
        if target is None:
            return None
        self._write_json(self.proposals_path, {"proposals": [p.to_dict() for p in proposals]})
        return target

    def _apply_approved_proposal(self, proposal: ImprovementProposal) -> None:
        if proposal.category == "workflow":
            data = self._read_json(self.workflows_path, {"workflows": {}})
            workflows = data.get("workflows", {})
            sig = str(proposal.payload.get("signature", proposal.title))
            workflows[sig] = {
                "steps": proposal.payload.get("steps", []),
                "approved_at": self._now_iso(),
            }
            self._write_json(self.workflows_path, {"workflows": workflows})

        elif proposal.category == "alias":
            data = self._read_json(self.aliases_path, {"aliases": {}})
            aliases = data.get("aliases", {})
            intent = str(proposal.payload.get("intent", ""))
            if intent:
                aliases[intent.replace("_", " ")] = intent
            self._write_json(self.aliases_path, {"aliases": aliases})

        elif proposal.category == "prompt":
            data = self._read_json(self.prompts_path, {"base_extensions": [], "updated_at": ""})
            extensions = data.get("base_extensions", [])
            ext = str(proposal.payload.get("extension", "")).strip()
            if ext and ext not in extensions:
                extensions.append(ext)
            data["base_extensions"] = extensions
            data["updated_at"] = self._now_iso()
            self._write_json(self.prompts_path, data)

    def get_prompt_extensions(self) -> List[str]:
        data = self._read_json(self.prompts_path, {"base_extensions": []})
        return [str(x) for x in data.get("base_extensions", []) if str(x).strip()]

    def get_aliases(self) -> Dict[str, str]:
        data = self._read_json(self.aliases_path, {"aliases": {}})
        return dict(data.get("aliases", {}))

    def get_workflows(self) -> Dict[str, Any]:
        data = self._read_json(self.workflows_path, {"workflows": {}})
        return dict(data.get("workflows", {}))

    def _update_evaluation_dataset(self, summary: AnalyticsSummary) -> None:
        cases = [
            {
                "intent": item["intent"],
                "observed_count": item["count"],
            }
            for item in summary.top_commands
        ]
        self._write_json(
            self.eval_dataset_path,
            {"updated_at": self._now_iso(), "cases": cases},
        )

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
