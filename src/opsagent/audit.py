"""Append-only, hash-chained audit trail."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db import AuditEvent, utcnow_iso

GENESIS = "0" * 64
_AUDIT_LOCK_ID = 727003
_HASHED_FIELDS = (
    "ts", "event_type", "actor", "run_id", "approval_id", "entity_id", "idempotency_key", "payload", "prev_hash",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _event_hash(event: AuditEvent) -> str:
    return sha256({name: getattr(event, name) for name in _HASHED_FIELDS})


def append(
    session: Session,
    event_type: str,
    *,
    actor: str,
    run_id: str | None = None,
    approval_id: str | None = None,
    entity_id: str | None = None,
    idempotency_key: str | None = None,
    payload: dict[str, Any] | None = None,
) -> AuditEvent:
    """Append within the caller's transaction, so an effect and its evidence commit together."""
    if session.get_bind().dialect.name == "postgresql":
        # One appender at a time, otherwise two events could share a prev_hash.
        session.execute(select(func.pg_advisory_xact_lock(_AUDIT_LOCK_ID)))
    last = session.scalar(select(AuditEvent.hash).order_by(AuditEvent.seq.desc()).limit(1))
    event = AuditEvent(
        ts=utcnow_iso(), event_type=event_type, actor=actor, run_id=run_id, approval_id=approval_id,
        entity_id=entity_id, idempotency_key=idempotency_key, payload=payload or {}, prev_hash=last or GENESIS,
    )
    event.hash = _event_hash(event)
    session.add(event)
    session.flush()
    return event


def verify_chain(session: Session) -> tuple[bool, int, int | None]:
    """Return (ok, events checked, seq of the first broken event)."""
    previous, count = GENESIS, 0
    for event in session.scalars(select(AuditEvent).order_by(AuditEvent.seq)):
        count += 1
        if event.prev_hash != previous or event.hash != _event_hash(event):
            return False, count, event.seq
        previous = event.hash
    return True, count, None
