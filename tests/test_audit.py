"""The audit trail is append-only and tamper-evident."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from conftest import approved_call
from opsagent import audit


def _replace(verb, seq="seq", hash_="hash"):
    """Write a forged copy of event 3 over the original."""
    middle = "run_id, approval_id, entity_id, idempotency_key, payload, prev_hash"
    return (
        f"{verb} INTO audit_log (seq, ts, event_type, actor, {middle}, hash) "
        f"SELECT {seq}, ts, event_type, 'mallory', {middle}, {hash_} FROM audit_log WHERE seq = 3"
    )


REPLACEMENTS = [
    _replace("REPLACE"), _replace("INSERT OR REPLACE"),
    _replace("INSERT OR REPLACE", hash_="'other'"),  # collides on seq only
    _replace("INSERT OR REPLACE", seq="NULL"),  # collides on the unique hash only
    _replace("INSERT OR IGNORE"),
]


@pytest.mark.parametrize(
    "sql", ["UPDATE audit_log SET actor = 'mallory'", "DELETE FROM audit_log", *REPLACEMENTS]
)
def test_database_refuses_changes(service, sql):
    approved_call(service)
    with pytest.raises(DBAPIError, match="append-only"), service.db.write() as session:
        session.execute(text(sql))


@pytest.mark.parametrize("sql", REPLACEMENTS)
def test_foreign_connections_cannot_replace_events(service, sql):
    """A connection we did not configure has recursive_triggers off, SQLite's default."""
    import sqlite3

    approved_call(service)
    connection = sqlite3.connect(service.db.engine.url.database)
    try:
        assert connection.execute("PRAGMA recursive_triggers").fetchone() == (0,)
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(sql)
    finally:
        connection.close()
    with service.db.read() as session:
        assert session.scalar(text("PRAGMA recursive_triggers")) == 1
        assert audit.verify_chain(session) == (True, 5, None)


def test_chain_detects_tampering_behind_the_triggers(service):
    approved_call(service)
    with service.db.read() as session:
        ok, count, _ = audit.verify_chain(session)
    assert ok and count == 5
    with service.db.write() as session:  # someone with DDL rights
        session.execute(text("DROP TRIGGER audit_log_no_update"))
        session.execute(text("UPDATE audit_log SET actor = 'mallory' WHERE seq = 3"))
    with service.db.read() as session:
        assert audit.verify_chain(session) == (False, 3, 3)


def test_effect_and_evidence_commit_together(service, business, monkeypatch):
    """If the audit event cannot be written, neither is the purchase order."""
    from conftest import PO_REQUEST, REQUESTER, start_executing, write_arguments

    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    start_executing(service, run.approval_id)
    arguments = write_arguments(service, run.approval_id)
    before = business()
    monkeypatch.setattr("opsagent.gateway.audit.append", lambda *a, **k: 1 / 0)
    assert not service.tools.call("create_purchase_order_draft", arguments).ok
    assert business() == before
