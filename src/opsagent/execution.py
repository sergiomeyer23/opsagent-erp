"""Who may drive a run, what it really did, and how it is brought to a definite end.

Everything here reads the append-only trail and the ERP rows under a lock on the run, instead of
trusting what tool calls reported. Writes hold the same lock until they commit, so each of these
transactions sees every write either finished or refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import audit
from .approvals import (
    ProposedAction,
    compensation_call,
    executed_writes,
    fingerprint,
    revoke_outstanding,
)
from .db import BUSINESS_MODELS, Approval, AuditEvent, Database, Run, row_to_dict, utcnow_iso
from .schemas import Change
from .tools import REGISTRY

_MODELS = {model.__tablename__: model for model in BUSINESS_MODELS}


class RunSuperseded(Exception):
    """Another worker took this run over; whoever sees this must stop touching it."""


@dataclass(frozen=True)
class CommittedWrite:
    entity_id: str
    approval_id: str
    compensable: bool
    undo: dict[str, Any]


@dataclass(frozen=True)
class CompensationResult:
    undone: list[str]
    remaining: list[str]


def owned_run(session: Session, run_id: str, epoch: int) -> Run:
    """Lock the run, provided the caller is still the worker in charge of it."""
    run = session.get(Run, run_id, with_for_update=True)
    if run is None:
        raise KeyError(run_id)
    if run.epoch != epoch:
        raise RunSuperseded(f"{run_id} was taken over by another worker")
    return run


class RunControl:
    def __init__(self, db: Database) -> None:
        self._db = db

    def claim(self, run_id: str) -> tuple[int, str | None]:
        """Take the run over, fencing off any earlier worker. Returns the new epoch and approval status.

        An approved run becomes executable here, in the hands of a worker, and not at decision time.
        """
        with self._db.write() as session:
            run = session.get(Run, run_id, with_for_update=True)
            if run is None:
                raise KeyError(run_id)
            run.epoch += 1
            decision = session.scalar(select(Approval.status).where(Approval.run_id == run_id))
            if decision == "approved" and run.status == "awaiting_approval":
                run.status, run.updated_at = "running", utcnow_iso()
            return run.epoch, decision

    def check(self, run_id: str, epoch: int) -> None:
        with self._db.read() as session:
            if session.scalar(select(Run.epoch).where(Run.id == run_id)) != epoch:
                raise RunSuperseded(f"{run_id} was taken over by another worker")

    def unmet_postcondition(self, run_id: str) -> str | None:
        """Compare what is stored now with what was approved. Returns the first difference, if any."""
        with self._db.read() as session:
            approval = session.scalar(select(Approval).where(Approval.run_id == run_id))
            approved = [ProposedAction.model_validate(a) for a in approval.actions] if approval else []
            events = {e.idempotency_key: e for e in executed_writes(session, run_id)}
            if set(events) != {a.idempotency_key for a in approved}:
                return "executed writes do not match the approved actions"
            expected: dict[tuple[str, str], dict[str, Any]] = {}
            for action in approved:
                event = events[action.idempotency_key]
                changes = [Change.model_validate(c) for c in event.payload["changes"]]
                if fingerprint(changes) != action.changes_fingerprint:
                    return f"the recorded effect of {action.tool} is not the approved one"
                for change in changes:  # in execution order, so a later action may build on an earlier one
                    fields = {name: change.after[name] for name in change.changed_fields}
                    expected.setdefault((change.entity_type, change.entity_id), {}).update(fields)
            for (table, key), fields in expected.items():
                row = session.get(_MODELS[table], key)
                stored = row_to_dict(row) if row is not None else {}
                wrong = sorted(name for name, value in fields.items() if name not in stored or stored[name] != value)
                if wrong:
                    return f"{key} is not stored as approved ({', '.join(wrong)})"
        return None

    def begin_compensation(self, run_id: str, epoch: int) -> list[CommittedWrite]:
        """Close the run for fresh writes, then list what is left to undo, newest first.

        Nothing is left once compensation was recorded as finished: a worker that resumes after a crash
        only has to read the result, and the gateway would refuse further undo calls anyway.
        """
        with self._db.write() as session:
            run = owned_run(session, run_id, epoch)
            run.status, run.updated_at = "compensating", utcnow_iso()
            revoke_outstanding(session, run, reason="compensation started")
            finished = select(AuditEvent.seq).where(
                AuditEvent.run_id == run_id, AuditEvent.event_type == "compensation.finished"
            )
            if session.scalar(finished.limit(1)) is not None:
                return []
            return [
                CommittedWrite(
                    entity_id=e.entity_id or "", approval_id=e.approval_id or "",
                    compensable=REGISTRY[e.payload["tool"]].compensable,
                    undo=compensation_call(run_id=run_id, entity_id=e.entity_id or "", key=e.idempotency_key or ""),
                )
                for e in reversed(executed_writes(session, run_id))
            ]

    def finish_compensation(self, run_id: str, epoch: int) -> CompensationResult:
        """Close the run for undo calls too, then report what was undone according to the trail."""
        with self._db.write() as session:
            run = owned_run(session, run_id, epoch)
            writes = executed_writes(session, run_id)[::-1]
            query = select(AuditEvent).where(AuditEvent.run_id == run_id)
            events = list(session.scalars(query.where(AuditEvent.event_type.startswith("compensation."))))
            cancelled = {e.entity_id for e in events if e.event_type == "compensation.executed"}
            result = CompensationResult(
                undone=[e.entity_id or "" for e in writes if e.entity_id in cancelled],
                remaining=[e.entity_id or "" for e in writes if e.entity_id not in cancelled],
            )
            if writes and not any(e.event_type == "compensation.finished" for e in events):
                audit.append(
                    session, "compensation.finished", actor="agent", run_id=run.id, approval_id=writes[0].approval_id,
                    payload={"undone": result.undone, "remaining": result.remaining},
                )
            return result
