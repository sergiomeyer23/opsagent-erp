"""Runtime settings (environment variables, prefix ``OPSAGENT_``)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODELS_FILE = Path(__file__).with_name("models.yaml")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPSAGENT_", env_file=".env", extra="ignore", env_ignore_empty=True)

    database_url: str = "sqlite:///data/opsagent.db"
    redis_url: str | None = None
    tool_transport: Literal["inprocess", "mcp"] = "inprocess"

    max_steps: int = Field(8, ge=1, le=20, description="Max tool steps the agent may plan and execute per run")
    token_budget: int = Field(30_000, ge=1, description="Max LLM tokens (input + output) per run")
    tool_timeout_s: float = Field(5.0, gt=0)
    tool_max_attempts: int = Field(2, ge=1)
    approval_ttl_hours: float = Field(24.0, gt=0)

    # Identity -> bearer token, as JSON objects. The server derives names from these, never from requests.
    requester_tokens: dict[str, SecretStr] = Field(default_factory=dict)
    approver_tokens: dict[str, SecretStr] = Field(default_factory=dict)
    insecure_demo_mode: bool = Field(False, description="No authentication: callers simply state who they are")

    llm_provider: Literal["simulated", "anthropic"] = "simulated"
    models_file: Path = DEFAULT_MODELS_FILE

    trace_exporter: Literal["none", "console", "otlp"] = "none"

    # The dataset is frozen in time, so "overdue" is evaluated against a fixed business date.
    business_date: date = date(2026, 1, 15)

    @model_validator(mode="after")
    def _check_tokens(self) -> Settings:
        if self.insecure_demo_mode and (self.requester_tokens or self.approver_tokens):
            raise ValueError("insecure_demo_mode and access tokens are mutually exclusive")
        owners: dict[str, str] = {}
        for tokens in (self.requester_tokens, self.approver_tokens):
            names = [name.strip().casefold() for name in tokens]
            if "" in names or len(set(names)) != len(names):
                raise ValueError("token identities must be non-empty and unique (case-insensitive)")
            for name, token in zip(names, tokens.values(), strict=True):
                if len(token.get_secret_value()) < 16:
                    raise ValueError(f"the token of {name!r} is shorter than 16 characters")
                # One person may hold both roles, but a token must never stand for two people.
                if owners.setdefault(token.get_secret_value(), name) != name:
                    raise ValueError(f"{name!r} shares a token with someone else")
        return self
