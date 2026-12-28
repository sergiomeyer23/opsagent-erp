"""Task -> model routing, token accounting and cost estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from opentelemetry import trace
from pydantic import BaseModel, Field

tracer = trace.get_tracer("opsagent.llm")

Task = Literal["triage", "plan", "summarize"]


class LLMError(Exception):
    """A failed call. It may still have consumed tokens, which count against the run's budget."""

    def __init__(self, message: str, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        super().__init__(message)
        self.input_tokens, self.output_tokens = input_tokens, output_tokens
        self.usage: Usage | None = None  # filled in by the router


class ModelTier(BaseModel):
    model: str
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


class RoutingConfig(BaseModel):
    tiers: dict[str, ModelTier]
    routing: dict[Task, str]

    @classmethod
    def load(cls, path: Path) -> RoutingConfig:
        config = cls.model_validate(yaml.safe_load(path.read_text()))
        missing = set(config.routing.values()) - set(config.tiers)
        if missing or "frontier" not in config.tiers:
            raise ValueError(f"models file must define tiers: {sorted(missing | {'frontier'})}")
        return config


class Usage(BaseModel):
    task: Task
    tier: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    #: What the same call would cost if every task went to the frontier tier.
    frontier_cost_usd: float


class Completion(BaseModel):
    output: Any
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    def count_input_tokens(
        self, *, task: Task, model: str, system: str, prompt: str, schema: type[BaseModel]
    ) -> int:
        """Input size of the call, known before making it."""
        ...

    def complete(
        self, *, task: Task, model: str, system: str, prompt: str, schema: type[BaseModel],
        max_output_tokens: int, context: dict[str, Any],
    ) -> Completion:
        """Raise LLMError rather than return output cut off at ``max_output_tokens``."""
        ...


def estimate_tokens(text: str) -> int:
    """Rough heuristic (4 characters per token), used by the simulated provider."""
    return max(1, len(text) // 4)


class ModelRouter:
    def __init__(self, provider: Provider, config: RoutingConfig) -> None:
        self.provider = provider
        self.config = config

    def count_input_tokens(self, task: Task, *, system: str, prompt: str, schema: type[BaseModel]) -> int:
        model = self.config.tiers[self.config.routing[task]].model
        return self.provider.count_input_tokens(task=task, model=model, system=system, prompt=prompt, schema=schema)

    def run(
        self, task: Task, *, system: str, prompt: str, schema: type[BaseModel], max_output_tokens: int,
        context: dict[str, Any],
    ) -> tuple[Any, Usage]:
        tier_name = self.config.routing[task]
        tier, frontier = self.config.tiers[tier_name], self.config.tiers["frontier"]
        with tracer.start_as_current_span(
            f"llm.{task}",
            attributes={
                "gen_ai.operation.name": "chat", "gen_ai.request.model": tier.model, "opsagent.tier": tier_name,
            },
        ) as span:

            def account(input_tokens: int, output_tokens: int) -> Usage:
                usage = Usage(
                    task=task, tier=tier_name, model=tier.model, input_tokens=input_tokens,
                    output_tokens=output_tokens, cost_usd=tier.cost(input_tokens, output_tokens),
                    frontier_cost_usd=frontier.cost(input_tokens, output_tokens),
                )
                span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
                span.set_attribute("opsagent.cost_usd_estimate", usage.cost_usd)
                return usage

            try:
                done = self.provider.complete(
                    task=task, model=tier.model, system=system, prompt=prompt, schema=schema,
                    max_output_tokens=max_output_tokens, context=context,
                )
            except LLMError as exc:
                if exc.input_tokens or exc.output_tokens:
                    exc.usage = account(exc.input_tokens, exc.output_tokens)
                raise
            return done.output, account(done.input_tokens, done.output_tokens)
