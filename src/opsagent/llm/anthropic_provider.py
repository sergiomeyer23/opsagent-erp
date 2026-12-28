"""Optional real provider using the official Anthropic SDK (``uv sync --extra anthropic``)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic import BaseModel, ConfigDict

from .router import Completion, LLMError, Task
from .types import PlannedCall, PlannerOutput

_EFFORT = {"triage": "low", "plan": "medium", "summarize": "low"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class _WireStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str
    #: Tool arguments differ per tool, which a strict output schema cannot express compactly, so they
    #: travel as JSON text. The graph validates them against the tool's own Pydantic model.
    args_json: str
    rationale: str


class _WirePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[_WireStep]
    final: bool
    clarification: str | None

    def to_plan(self) -> PlannerOutput:
        steps = []
        for step in self.steps:
            args = json.loads(step.args_json or "{}")
            if not isinstance(args, dict):
                raise ValueError("args_json must be a JSON object")
            steps.append(PlannedCall(tool=step.tool, args=args, rationale=step.rationale))
        return PlannerOutput(steps=steps, final=self.final, clarification=self.clarification)


class AnthropicProvider:
    def __init__(self, client: Any | None = None, *, timeout_s: float = 120.0) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("install the 'anthropic' extra to use OPSAGENT_LLM_PROVIDER=anthropic") from exc
        self._sdk = anthropic
        # Credentials are resolved by the SDK (ANTHROPIC_API_KEY or an `ant auth login` profile).
        self._client = client or anthropic.Anthropic(timeout=timeout_s)

    def _request(self, task: Task, model: str, system: str, prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
        """The part that is both counted and sent."""
        wire = self._sdk.transform_schema(_WirePlan if task == "plan" else schema)
        return {
            "model": model,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": _EFFORT[task], "format": {"type": "json_schema", "schema": wire}},
        }

    @contextmanager
    def _api_errors(self) -> Iterator[None]:
        try:
            yield
        except self._sdk.APIConnectionError as exc:
            raise LLMError("could not reach the model provider") from exc
        except self._sdk.RateLimitError as exc:
            raise LLMError("model provider rate limit reached") from exc
        except self._sdk.APIStatusError as exc:
            raise LLMError(f"model provider returned HTTP {exc.status_code}") from exc

    def count_input_tokens(
        self, *, task: Task, model: str, system: str, prompt: str, schema: type[BaseModel]
    ) -> int:
        with self._api_errors():  # a free endpoint, and far closer than a characters-per-token guess
            return self._client.beta.messages.count_tokens(
                **self._request(task, model, system, prompt, schema)
            ).input_tokens

    def complete(
        self, *, task: Task, model: str, system: str, prompt: str, schema: type[BaseModel],
        max_output_tokens: int, context: dict[str, Any],
    ) -> Completion:
        extra: dict[str, Any] = {}
        if model.startswith(("claude-opus", "claude-sonnet", "claude-fable")):
            # If a safety classifier declines the request, let the API re-run it on a fallback model.
            extra = {"betas": [_FALLBACK_BETA], "fallbacks": "default"}
        with self._api_errors():
            # create() and not parse(): parse() raises on truncated JSON and loses the usage with it.
            response = self._client.beta.messages.create(
                **self._request(task, model, system, prompt, schema), max_tokens=max_output_tokens, **extra
            )
        used = _tokens_used(response.usage)

        def failed(reason: str) -> LLMError:
            return LLMError(reason, input_tokens=used[0], output_tokens=used[1])

        text = "".join(block.text for block in response.content if block.type == "text")
        if response.stop_reason != "end_turn" or not text:
            raise failed(f"no usable model output (stop_reason={response.stop_reason})")
        try:
            output = (_WirePlan if task == "plan" else schema).model_validate_json(text)
            if isinstance(output, _WirePlan):
                output = output.to_plan()
        except ValueError as exc:  # includes ValidationError and JSONDecodeError
            raise failed("model output did not match the schema") from exc
        return Completion(output=output, input_tokens=used[0], output_tokens=used[1])


def _tokens_used(usage: Any) -> tuple[int, int]:
    """(input, output) billed, including a declined attempt that a fallback model then repeated.

    Cache reads and writes are priced differently; the estimate bills them all as plain input.
    """

    def total(entry: Any) -> tuple[int, int]:
        cached = (entry.cache_read_input_tokens or 0) + (entry.cache_creation_input_tokens or 0)
        return entry.input_tokens + cached, entry.output_tokens

    overall = total(usage)
    attempts = [total(entry) for entry in usage.iterations or []]
    return max(overall[0], sum(a[0] for a in attempts)), max(overall[1], sum(a[1] for a in attempts))
