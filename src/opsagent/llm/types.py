"""Structured outputs the models must produce."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TriageOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["in_scope", "out_of_scope", "unsafe"]
    reason: str
    entity_ids: list[str]


class PlannedCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class PlannerOutput(BaseModel):
    steps: list[PlannedCall] = Field(default_factory=list)
    final: bool = Field(True, description="False: run these reads, then plan again with their results")
    clarification: str | None = Field(None, description="Question for the user when the request is incomplete")


class SummaryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


class Observation(BaseModel):
    """Result of an executed step, as shown to the planner and summariser."""

    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
