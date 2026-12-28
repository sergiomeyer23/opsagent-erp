"""Single choke point for tool calls: validation, approval, idempotency, timeout, tracing.

Both the in-process client and the MCP server call through here, so the guarantees do not depend on
which agent, model or transport is asking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from opentelemetry import trace
from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import IntegrityError, OperationalError

from . import approvals, audit
from .db import Approval, Database, IdempotencyRecord
from .deadline import CommitGuard, run_with_deadline
from .errors import ErrorCode, ToolError
from .locks import LockManager, LockTimeout
from .schemas import ToolEnvelope, ToolFailure, WriteControl
from .tools import REGISTRY, ToolContext, ToolSpec

tracer = trace.get_tracer("opsagent.gateway")

_DENIALS = (ErrorCode.APPROVAL_REQUIRED, ErrorCode.APPROVAL_MISMATCH, ErrorCode.RUN_NOT_ACTIVE)


@dataclass
class Fault:
    """Test-only failure injection.

    ``error``: fail before doing anything. ``delay``: stall long enough to hit the timeout.
    ``lost_response``: commit, then fail to report it (the classic ambiguous write).
    """

    tool: str
    kind: str
    times: int = 1
    delay_s: float = 0.5


@dataclass
class ToolGateway:
    db: Database
    locks: LockManager
    business_date: date
    timeout_s: float = 5.0
    faults: list[Fault] = field(default_factory=list)

    def call(self, tool: str, arguments: dict[str, Any]) -> ToolEnvelope[Any]:
        with tracer.start_as_current_span(f"tool.{tool}", attributes={"opsagent.tool": tool}) as span:
            started = time.perf_counter()
            try:
                spec = REGISTRY.get(tool)
                if spec is None:
                    raise ToolError(ErrorCode.UNKNOWN_TOOL, f"unknown tool {tool!r}")
                span.set_attribute("opsagent.tool.is_write", spec.is_write)
                args = _validate(spec, arguments)
                envelope = run_with_deadline(
                    lambda guard: self._execute(spec, args, guard), name=spec.name, timeout_s=self.timeout_s
                )
            except ToolError as exc:
                envelope = _failure(exc)
            except LockTimeout:
                envelope = _failure(ToolError(ErrorCode.UNAVAILABLE, "resource is locked", retryable=True))
            except OperationalError:
                envelope = _failure(ToolError(ErrorCode.UNAVAILABLE, "database unavailable", retryable=True))
            except IntegrityError:
                # Lost a race on the idempotency key; a retry returns the winner's result.
                envelope = _failure(ToolError(ErrorCode.UNAVAILABLE, "concurrent write", retryable=True))
            except Exception as exc:  # noqa: BLE001 - the boundary must never leak a traceback to a model
                span.record_exception(exc)
                envelope = _failure(ToolError(ErrorCode.INTERNAL, f"internal error ({type(exc).__name__})"))
            span.set_attribute("opsagent.tool.ok", envelope.ok)
            span.set_attribute("opsagent.tool.replayed", envelope.replayed)
            span.set_attribute("opsagent.tool.duration_ms", (time.perf_counter() - started) * 1000)
            if envelope.error:
                span.set_attribute("error.type", envelope.error.code.value)
            return envelope

    # --- execution --------------------------------------------------------------------

    def _execute(self, spec: ToolSpec, args: BaseModel, guard: CommitGuard) -> ToolEnvelope[Any]:
        fault = self._take_fault(spec.name)
        if fault and fault.kind == "delay":
            time.sleep(fault.delay_s)
        if fault and fault.kind == "error":
            raise ToolError(ErrorCode.UNAVAILABLE, f"{spec.name} is unavailable", retryable=True)

        if not spec.is_write:
            with self.db.read() as session:
                return ToolEnvelope(ok=True, data=spec.handler(ToolContext(session, self.business_date), args))

        envelope = self._execute_write(spec, args, guard)
        if fault and fault.kind == "lost_response":
            raise ToolError(ErrorCode.OUTCOME_UNKNOWN, f"{spec.name}: connection lost after send", retryable=True)
        return envelope

    def _execute_write(self, spec: ToolSpec, full: BaseModel, guard: CommitGuard) -> ToolEnvelope[Any]:
        assert isinstance(full, WriteControl)
        key, approval_id = full.idempotency_key, full.approval_id
        args = spec.args_model.model_validate(full.model_dump(exclude=set(WriteControl.model_fields)))
        args_json = args.model_dump(mode="json")
        request_hash = approvals.action_hash(spec.name, args_json, key)
        try:
            with (
                self.locks.hold(f"idem:{key}", wait_s=self.timeout_s),
                self.db.write(statement_timeout_s=2 * self.timeout_s) as session,
            ):
                approval, action = approvals.authorize_write(
                    session, tool=spec.name, args=args_json, idempotency_key=key, approval_id=approval_id
                )
                previous = session.get(IdempotencyRecord, key)
                if previous is not None:
                    if previous.request_hash != request_hash:
                        raise ToolError(ErrorCode.IDEMPOTENCY_CONFLICT, f"key {key} was used for a different call")
                    return ToolEnvelope(
                        ok=True, data=spec.output_model.model_validate(previous.response), replayed=True
                    )

                if action is not None:
                    approvals.require_executing(session, approval)
                ctx = ToolContext(session, self.business_date, run_id=approval.run_id, approval_id=approval_id)
                output = spec.handler(ctx, args)
                changes = ctx.changes()
                if action is not None and approvals.fingerprint(changes) != action.changes_fingerprint:
                    raise ToolError(
                        ErrorCode.STALE_APPROVAL, "data changed since approval; the effect would differ from the diff"
                    )
                response = output.model_dump(mode="json")
                session.add(
                    IdempotencyRecord(key=key, tool=spec.name, request_hash=request_hash, response=response)
                )
                audit.append(
                    session, "write.executed" if action else "compensation.executed", actor="agent",
                    run_id=approval.run_id, approval_id=approval_id, entity_id=response["id"], idempotency_key=key,
                    payload={
                        "tool": spec.name, "args": args_json,
                        "changes": [c.model_dump(mode="json") for c in changes],
                        "approved_by": approval.decided_by,
                    },
                )
                guard.claim_commit()
            return ToolEnvelope(ok=True, data=output)
        except ToolError as exc:
            self._audit_refusal(spec.name, key, approval_id, exc)
            raise

    def _audit_refusal(self, tool: str, key: str, approval_id: str, exc: ToolError) -> None:
        denied = exc.code in _DENIALS
        with self.db.write() as session:
            approval = session.get(Approval, approval_id)  # the id comes from the caller and may be made up
            audit.append(
                session, "write.denied" if denied else "write.failed", actor="agent",
                run_id=approval.run_id if approval else None, approval_id=approval_id, idempotency_key=key,
                payload={"tool": tool, "code": exc.code.value, "message": exc.message},
            )

    def _take_fault(self, tool: str) -> Fault | None:
        for fault in self.faults:
            if fault.tool == tool and fault.times > 0:
                fault.times -= 1
                return fault
        return None


def _validate(spec: ToolSpec, arguments: dict[str, Any]) -> BaseModel:
    try:
        return spec.input_model.model_validate(arguments)
    except ValidationError as exc:
        raise ToolError(ErrorCode.INVALID_ARGUMENT, describe_validation_error(exc)) from None


def describe_validation_error(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors(include_url=False)[:5]
    )


def _failure(exc: ToolError) -> ToolEnvelope[Any]:
    return ToolEnvelope(ok=False, error=ToolFailure(code=exc.code, message=exc.message, retryable=exc.retryable))
