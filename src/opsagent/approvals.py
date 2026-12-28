"""Approval requests: exact previews, one-time decisions, and the check every write must pass."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from . import audit
from .db import Approval, AuditEvent, Database, Run, utcnow_iso
from .deadline import CommitGuard, run_with_deadline
from .errors import ErrorCode, ToolError
from .schemas import Change
from .tools import REGISTRY, ToolContext


class ProposedAction(BaseModel):
    tool: str
    args: dict[str, Any]
    idempotency_key: str
    action_hash: str
    compensable: bool
    changes: list[Change]
    changes_fingerprint: str


class DecisionConflict(Exception):
    """The approval was already decided."""


class ProposalChanged(DecisionConflict):
    """What would be approved is not what was requested, or not what the reviewer saw."""


class SelfApproval(Exception):
    """Requester and approver must be different people."""


def action_hash(tool: str, args: dict[str, Any], idempotency_key: str) -> str:
    """Binds an approval to one tool, one set of arguments and one idempotency key."""
    return audit.sha256({"tool": tool, "args": args, "key": idempotency_key})


def proposal_digest(approval: Approval) -> str:
    """Identifies everything a reviewer bases the decision on."""
    return audit.sha256(
        {"requested_by": approval.requested_by, "message": approval.message, "actions": approval.actions}
    )


def compensation_call(*, run_id: str, entity_id: str, key: str) -> dict[str, Any]:
    """The only ``cancel_draft`` call that may undo a write. The agent uses it, the gateway demands it."""
    return {
        "draft_id": entity_id, "reason": f"Compensation for failed run {run_id}", "idempotency_key": f"comp:{key}",
    }


def fingerprint(changes: list[Change]) -> str:
    """Hash of the effect. Newly assigned document numbers are masked: they may shift harmlessly."""
    text = audit.canonical_json([c.model_dump(mode="json") for c in changes])
    for index, change in enumerate(c for c in changes if c.operation == "create"):
        text = text.replace(f'"{change.entity_id}"', f'"<new:{index}>"')
    return audit.sha256(text)


class _Rollback(Exception):
    pass


class ApprovalService:
    def __init__(self, db: Database, *, business_date: Any, ttl_hours: float, timeout_s: float = 5.0) -> None:
        self._db = db
        self._business_date = business_date
        self._ttl = timedelta(hours=ttl_hours)
        self._timeout_s = timeout_s

    def preview(self, actions: list[tuple[str, dict[str, Any], str]]) -> list[ProposedAction]:
        """Run the real handlers in a transaction that is always rolled back.

        The diff is therefore what execution would do, not a second implementation of it. Policy
        violations and unknown entities surface here, before anyone is asked to approve. Each action
        gets the time a real call would get; whether or not it finishes in time, nothing is kept.
        """
        irreversible = [tool for tool, _, _ in actions if not REGISTRY[tool].compensable]
        if len(irreversible) > 1:
            # Irreversible writes run last, so one of them can never strand another. Two could.
            raise ToolError(
                ErrorCode.INVALID_PLAN,
                f"{len(irreversible)} actions cannot be undone ({', '.join(irreversible)}); "
                "request them one at a time, so that a failure cannot leave them half done",
            )
        timeout_s = self._timeout_s * len(actions)
        return run_with_deadline(
            lambda guard: self._dry_run(actions, guard, timeout_s), name="preview", timeout_s=timeout_s
        )

    def _dry_run(
        self, actions: list[tuple[str, dict[str, Any], str]], guard: CommitGuard, timeout_s: float
    ) -> list[ProposedAction]:
        proposed: list[ProposedAction] = []
        try:
            with self._db.write(statement_timeout_s=timeout_s) as session:
                for tool, args, key in actions:
                    if guard.abandoned:
                        break
                    spec = REGISTRY[tool]
                    ctx = ToolContext(session, self._business_date)
                    spec.handler(ctx, spec.args_model.model_validate(args))
                    changes = ctx.changes()
                    proposed.append(
                        ProposedAction(
                            tool=tool, args=args, idempotency_key=key, action_hash=action_hash(tool, args, key),
                            compensable=spec.compensable, changes=changes, changes_fingerprint=fingerprint(changes),
                        )
                    )
                raise _Rollback
        except _Rollback:
            return proposed

    def request(self, *, run_id: str, requested_by: str, message: str, actions: list[ProposedAction]) -> str:
        """Record a pending approval. Idempotent per run, so a crashed node can safely re-run."""
        with self._db.write() as session:
            existing = session.scalar(select(Approval).where(Approval.run_id == run_id))
            if existing:
                return existing.id
            payload = [a.model_dump(mode="json") for a in actions]
            approval = Approval(
                id=f"APR-{run_id.removeprefix('run_')}", run_id=run_id, status="pending", requested_by=requested_by,
                message=message, actions=payload, expires_at=(datetime.now(UTC) + self._ttl).isoformat(),
            )
            session.add(approval)
            audit.append(
                session, "approval.requested", actor="agent", run_id=run_id, approval_id=approval.id,
                payload={"tools": [a.tool for a in actions], "proposal_digest": proposal_digest(approval)},
            )
            return approval.id

    def decide(
        self, approval_id: str, *, approve: bool, approver: str, seen_digest: str, comment: str = "",
        authenticated: bool = False,
    ) -> str:
        """Record the human decision and its audit event atomically. Returns the resulting status.

        ``seen_digest`` identifies the proposal the reviewer was shown. It must equal both the current
        proposal and the one originally requested, which is taken from the append-only trail.
        """
        with self._db.write() as session:
            approval = session.get(Approval, approval_id, with_for_update=True)
            if approval is None:
                raise KeyError(approval_id)
            if approval.status != "pending":
                raise DecisionConflict(f"{approval_id} is already {approval.status}")
            if approver.strip().casefold() == approval.requested_by.strip().casefold():
                raise SelfApproval("requester cannot approve or reject their own request")
            digest = proposal_digest(approval)
            requested = session.scalar(
                select(AuditEvent)
                .where(AuditEvent.approval_id == approval_id, AuditEvent.event_type == "approval.requested")
            )
            if requested is None or requested.payload.get("proposal_digest") != digest:
                raise ProposalChanged(f"{approval_id} no longer matches what was originally requested")
            if seen_digest != digest:
                raise ProposalChanged(f"{approval_id} is not the proposal you reviewed; reload it")
            now = utcnow_iso()
            expired = datetime.now(UTC) >= datetime.fromisoformat(approval.expires_at)
            status = "expired" if expired else "approved" if approve else "rejected"
            changed = session.execute(
                update(Approval)
                .where(Approval.id == approval_id, Approval.status == "pending")
                .values(status=status, decided_by=approver, decided_at=now, comment=comment)
            )
            if changed.rowcount != 1:
                raise DecisionConflict(f"{approval_id} was decided concurrently")
            audit.append(
                session, f"approval.{status}", actor=approver, run_id=approval.run_id, approval_id=approval_id,
                payload={"comment": comment, "proposal_digest": digest, "authenticated": authenticated},
            )
            return status

    def status(self, approval_id: str) -> str:
        with self._db.read() as session:
            approval = session.get(Approval, approval_id)
            return approval.status if approval else "missing"


def authorize_write(
    session: Session, *, tool: str, args: dict[str, Any], idempotency_key: str, approval_id: str
) -> tuple[Approval, ProposedAction | None]:
    """Match a write against a human decision, inside the write's own transaction.

    This says the call *was* approved, which is enough to replay its stored result. Causing the effect
    also needs ``require_executing``. Returns the approval plus the approved action, or ``None`` as the
    action when this is the pre-authorised compensation of a document that the same approval created.
    """
    approval = session.get(Approval, approval_id)
    if approval is None or approval.status != "approved":
        state = approval.status if approval else "unknown"
        raise ToolError(ErrorCode.APPROVAL_REQUIRED, f"{tool} needs an approved request ({approval_id}: {state})")

    # The mutable approvals row is not enough: the append-only trail must hold a matching decision.
    evidence = session.scalar(
        select(AuditEvent).where(
            AuditEvent.approval_id == approval_id, AuditEvent.event_type == "approval.approved"
        )
    )
    if evidence is None or evidence.payload.get("proposal_digest") != proposal_digest(approval):
        raise ToolError(
            ErrorCode.APPROVAL_REQUIRED, f"no matching approval decision in the audit trail for {approval_id}"
        )

    wanted = action_hash(tool, args, idempotency_key)
    for raw in approval.actions:
        if raw["action_hash"] == wanted:
            return approval, ProposedAction.model_validate(raw)

    if tool == "cancel_draft" and _is_compensation(session, approval, args, idempotency_key):
        return approval, None
    raise ToolError(ErrorCode.APPROVAL_MISMATCH, f"{approval_id} does not cover this exact {tool} call")


def require_executing(session: Session, approval: Approval) -> None:
    """An approval is spent when its run ends. Holding the run row until commit makes this a barrier:
    a run cannot start compensating, or finish, while one of its writes is still in flight.
    """
    run = session.get(Run, approval.run_id, with_for_update=True)
    if run is None or run.status != "running" or _has_event(session, approval.id, "approval.revoked"):
        state = run.status if run else "missing"
        raise ToolError(ErrorCode.RUN_NOT_ACTIVE, f"{approval.id} is spent: its run is {state}, not executing")


def revoke_outstanding(session: Session, run: Run, *, reason: str) -> None:
    """Withdraw approved actions that never ran. Recorded in the trail, where it cannot be undone."""
    approval = session.scalar(select(Approval).where(Approval.run_id == run.id))
    if approval is None or approval.status != "approved" or _has_event(session, approval.id, "approval.revoked"):
        return
    done = {e.idempotency_key for e in executed_writes(session, run.id)}
    outstanding = [a["idempotency_key"] for a in approval.actions if a["idempotency_key"] not in done]
    if outstanding:
        audit.append(
            session, "approval.revoked", actor="agent", run_id=run.id, approval_id=approval.id,
            payload={"reason": reason, "idempotency_keys": outstanding},
        )


def executed_writes(session: Session, run_id: str) -> list[AuditEvent]:
    query = select(AuditEvent).where(AuditEvent.run_id == run_id, AuditEvent.event_type == "write.executed")
    return list(session.scalars(query.order_by(AuditEvent.seq)))


def _has_event(session: Session, approval_id: str, event_type: str) -> bool:
    query = select(AuditEvent.seq).where(AuditEvent.approval_id == approval_id, AuditEvent.event_type == event_type)
    return session.scalar(query.limit(1)) is not None


def _is_compensation(session: Session, approval: Approval, args: dict[str, Any], key: str) -> bool:
    """Only while the owning run is compensating, and only the exact call that undoes one of its writes."""
    run = session.get(Run, approval.run_id, with_for_update=True)
    if run is None or run.status != "compensating" or _has_event(session, approval.id, "compensation.finished"):
        return False
    call = {**args, "idempotency_key": key}
    return any(
        REGISTRY[e.payload["tool"]].compensable
        and call == compensation_call(run_id=run.id, entity_id=e.entity_id or "", key=e.idempotency_key or "")
        for e in executed_writes(session, run.id)
    )
