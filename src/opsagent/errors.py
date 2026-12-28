"""Error taxonomy shared by tools, gateway, graph and API."""

from __future__ import annotations

from enum import StrEnum


class ErrorCode(StrEnum):
    # Deterministic refusals: retrying the same call cannot help.
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    INVALID_PLAN = "INVALID_PLAN"
    NOT_FOUND = "NOT_FOUND"
    INVALID_STATE = "INVALID_STATE"
    POLICY_VIOLATION = "POLICY_VIOLATION"
    # Approval / idempotency enforcement.
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    APPROVAL_MISMATCH = "APPROVAL_MISMATCH"
    STALE_APPROVAL = "STALE_APPROVAL"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"
    RUN_NOT_ACTIVE = "RUN_NOT_ACTIVE"  # approved once, but its run is no longer executing
    # Infrastructure.
    TIMEOUT = "TIMEOUT"  # certain: nothing was or will be committed
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"  # a write may have committed; retry with the same key or reconcile
    UNAVAILABLE = "UNAVAILABLE"
    INTERNAL = "INTERNAL"
    LLM_ERROR = "LLM_ERROR"
    # Run limits and post-conditions.
    STEP_LIMIT = "STEP_LIMIT"
    TOKEN_BUDGET = "TOKEN_BUDGET"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"


#: Refusals caused by the request or business rules rather than by a malfunction.
BUSINESS_ERRORS = frozenset(
    {
        ErrorCode.UNKNOWN_TOOL,
        ErrorCode.INVALID_ARGUMENT,
        ErrorCode.INVALID_PLAN,
        ErrorCode.NOT_FOUND,
        ErrorCode.INVALID_STATE,
        ErrorCode.POLICY_VIOLATION,
    }
)


class ToolError(Exception):
    def __init__(self, code: ErrorCode, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
