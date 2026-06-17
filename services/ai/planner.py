# services/ai/planner.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from services.ai.llm import LLMClient, get_default_client


@dataclass
class PlanStep:
    """
    A single executable step in a plan.
    """
    step_id: int
    title: str
    description: str
    tool: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[int] = field(default_factory=list)
    risky: bool = False


@dataclass
class ExecutionPlan:
    """
    Full plan returned by the planner.
    """
    goal: str
    summary: str
    steps: List[PlanStep] = field(default_factory=list)
    estimated_complexity: str = "medium"
    needs_confirmation: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)


class TaskPlanner:
    """
    Breaks a command into a structured execution plan.

    Example:
        planner = TaskPlanner()
        plan = planner.plan("Open VS Code and create a new React app")
    """

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or get_default_client()

    def plan(
        self,
        goal: str,
        *,
        context: Optional[List[Dict[str, str]]] = None,
    ) -> ExecutionPlan:
        """
        Generate a structured plan for the given goal.
        """
        messages = [{"role": "system", "content": self._system_prompt()}]

        if context:
            messages.extend(context)

        messages.append(
            {
                "role": "user",
                "content": f"Create an execution plan for this task:\n\n{goal}",
            }
        )

        data = self.llm.chat_json(messages)

        steps_data = data.get("steps", [])
        steps: List[PlanStep] = []

        if isinstance(steps_data, list):
            for idx, item in enumerate(steps_data, start=1):
                if not isinstance(item, dict):
                    continue

                try:
                    step_id = int(item.get("step_id", idx))
                except (TypeError, ValueError):
                    step_id = idx

                title = str(item.get("title", f"Step {idx}"))
                description = str(item.get("description", ""))
                tool = str(item.get("tool", "chat"))
                arguments = item.get("arguments", {})
                if not isinstance(arguments, dict):
                    arguments = {}

                depends_on = item.get("depends_on", [])
                if not isinstance(depends_on, list):
                    depends_on = []

                risky = bool(item.get("risky", False))

                steps.append(
                    PlanStep(
                        step_id=step_id,
                        title=title,
                        description=description,
                        tool=tool,
                        arguments=arguments,
                        depends_on=[int(x) for x in depends_on if self._is_int_like(x)],
                        risky=risky,
                    )
                )

        estimated_complexity = str(data.get("estimated_complexity", "medium")).lower()
        if estimated_complexity not in {"low", "medium", "high"}:
            estimated_complexity = "medium"

        needs_confirmation = bool(data.get("needs_confirmation", False))

        return ExecutionPlan(
            goal=str(data.get("goal", goal)),
            summary=str(data.get("summary", "")),
            steps=steps,
            estimated_complexity=estimated_complexity,
            needs_confirmation=needs_confirmation,
            raw=data,
        )

    def plan_many(self, goals: List[str]) -> List[ExecutionPlan]:
        """
        Plan multiple goals independently.
        """
        return [self.plan(goal) for goal in goals]

    @staticmethod
    def _is_int_like(value: Any) -> bool:
        try:
            int(value)
            return True
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _system_prompt() -> str:
        return """
You are a task planner for a personal AI assistant.

Convert the user's goal into a clear execution plan.

Return valid JSON with this exact shape:
{
  "goal": "short restatement of the user's request",
  "summary": "brief summary of the plan",
  "estimated_complexity": "low|medium|high",
  "needs_confirmation": true,
  "steps": [
    {
      "step_id": 1,
      "title": "short step title",
      "description": "what this step does",
      "tool": "chat|memory|automation|voice|planning|vision|system",
      "arguments": {
        "key": "value"
      },
      "depends_on": [0],
      "risky": false
    }
  ]
}

Rules:
- Keep steps small, practical, and executable.
- Use 1 to 7 steps unless the task is truly complex.
- Mark risky steps correctly.
- If a task involves deleting files, sending messages, payments, account changes, or other sensitive actions, set needs_confirmation=true.
- Use "automation" for browser/app/file actions.
- Use "vision" for screenshot-based inspection.
- Use "system" for OS-level or sensitive operations.
- Use "planning" for scheduling or organizing tasks.
- Use "chat" for explanation-only tasks.
""".strip()


def create_plan(
    goal: str,
    *,
    context: Optional[List[Dict[str, str]]] = None,
    llm: Optional[LLMClient] = None,
) -> ExecutionPlan:
    """
    Convenience helper for direct use.
    """
    return TaskPlanner(llm=llm).plan(goal, context=context)