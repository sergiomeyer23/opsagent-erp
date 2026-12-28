"""Pydantic state shared by the graph nodes and checkpointed after each of them."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..llm import Observation, TriageOutput, Usage
from ..schemas import ToolEnvelope, ToolFailure


class RunStatus(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPENSATING = "compensating"
    # terminal
    COMPLETED = "completed"
    REJECTED = "rejected"  # a human said no
    EXPIRED = "expired"  # nobody decided in time
    REFUSED = "refused"  # unsafe request
    OUT_OF_SCOPE = "out_of_scope"
    NEEDS_CLARIFICATION = "needs_clarification"
    BLOCKED = "blocked"  # business rule, unknown entity or invalid plan; nothing was written
    LIMIT_EXCEEDED = "limit_exceeded"
    FAILED = "failed"  # malfunction; nothing was written
    COMPENSATED = "compensated"  # malfunction after a write; the write was undone
    COMPENSATION_FAILED = "compensation_failed"  # needs a human

    @property
    def terminal(self) -> bool:
        return self not in (RunStatus.RUNNING, RunStatus.AWAITING_APPROVAL, RunStatus.COMPENSATING)


class PlanStep(BaseModel):
    index: int
    tool: str
    args: dict[str, Any]
    is_write: bool
    idempotency_key: str | None = None
    result: ToolEnvelope[Any] | None = None
    attempts: int = 0

    def observation(self) -> Observation | None:
        if self.result is None or not self.result.ok:
            return None
        return Observation(tool=self.tool, args=self.args, result=self.result.data or {})


class AgentState(BaseModel):
    run_id: str
    message: str
    requested_by: str
    request_key: str
    #: Fencing token of the worker running the graph. Set per invocation; the checkpointed value is stale.
    epoch: int = 0

    status: RunStatus = RunStatus.RUNNING
    triage: TriageOutput | None = None
    steps: list[PlanStep] = Field(default_factory=list)
    cursor: int = 0
    plan_final: bool = False
    approval_id: str | None = None
    decision: Literal["approved", "rejected", "expired"] | None = None
    compensated: list[str] = Field(default_factory=list)
    usage: list[Usage] = Field(default_factory=list)
    error: ToolFailure | None = None
    answer: str = ""

    @property
    def tokens_used(self) -> int:
        return sum(u.input_tokens + u.output_tokens for u in self.usage)

    @property
    def observations(self) -> list[Observation]:
        return [o for step in self.steps if (o := step.observation())]

    @property
    def next_step(self) -> PlanStep | None:
        return self.steps[self.cursor] if self.cursor < len(self.steps) else None

    @property
    def write_attempted(self) -> bool:
        return any(step.is_write and step.attempts for step in self.steps)
