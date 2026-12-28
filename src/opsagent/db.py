"""Relational model and transaction helpers (PostgreSQL in production, SQLite locally)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Date, ForeignKey, String, Text, create_engine, event, func, select, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[dict[str, Any]]: JSON}


# --- mock ERP master data -------------------------------------------------------------


class Customer(Base):
    __tablename__ = "customers"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str]
    segment: Mapped[str]
    status: Mapped[str]
    credit_limit_cents: Mapped[int]
    notes: Mapped[str] = mapped_column(Text, default="")


class Supplier(Base):
    __tablename__ = "suppliers"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str]
    category: Mapped[str]
    approved: Mapped[bool]
    payment_terms_days: Mapped[int]


class InventoryItem(Base):
    __tablename__ = "inventory"
    sku: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str]
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.id"))
    unit_cost_cents: Mapped[int]
    on_hand: Mapped[int]
    reserved: Mapped[int]
    reorder_point: Mapped[int]


class Order(Base):
    __tablename__ = "orders"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"))
    status: Mapped[str]
    ordered_on: Mapped[date] = mapped_column(Date)
    total_cents: Mapped[int]
    lines: Mapped[list[dict[str, Any]]]


class Title(Base):
    """A receivable or payable title (open invoice)."""

    __tablename__ = "titles"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    kind: Mapped[str]  # receivable | payable
    party_id: Mapped[str]
    amount_cents: Mapped[int]
    due_date: Mapped[date] = mapped_column(Date)
    status: Mapped[str]  # open | paid
    schedule_id: Mapped[str | None] = mapped_column(String(16), default=None)


class PolicyLimit(Base):
    __tablename__ = "policy_limits"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[int]
    description: Mapped[str]


# --- documents the agent may create ---------------------------------------------------


class Provenance:
    """Which run/approval produced a document. Excluded from diffs."""

    run_id: Mapped[str | None] = mapped_column(String(40), default=None)
    approval_id: Mapped[str | None] = mapped_column(String(40), default=None)
    created_at: Mapped[str] = mapped_column(String(40), default=utcnow_iso)


class PurchaseOrder(Provenance, Base):
    __tablename__ = "purchase_orders"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.id"))
    status: Mapped[str]  # draft | submitted | cancelled
    total_cents: Mapped[int]
    lines: Mapped[list[dict[str, Any]]]
    note: Mapped[str] = mapped_column(Text, default="")


class PaymentSchedule(Provenance, Base):
    __tablename__ = "payment_schedules"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    status: Mapped[str]  # draft | cancelled
    pay_on: Mapped[date] = mapped_column(Date)
    total_cents: Mapped[int]
    items: Mapped[list[dict[str, Any]]]


class Ticket(Provenance, Base):
    __tablename__ = "tickets"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    status: Mapped[str]  # open | cancelled
    subject: Mapped[str]
    body: Mapped[str] = mapped_column(Text, default="")
    priority: Mapped[str]
    related_entity_id: Mapped[str | None] = mapped_column(String(16), default=None)


class Counter(Base):
    """Document number sequences, incremented inside the write transaction."""

    __tablename__ = "counters"
    name: Mapped[str] = mapped_column(String(16), primary_key=True)
    value: Mapped[int]


# --- control plane --------------------------------------------------------------------


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    request_key: Mapped[str] = mapped_column(String(128), unique=True)
    message: Mapped[str] = mapped_column(Text)
    requested_by: Mapped[str] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(32))
    #: Fencing token: bumped by each worker that takes the run over, so a superseded one can be refused.
    epoch: Mapped[int] = mapped_column(default=0)
    approval_id: Mapped[str | None] = mapped_column(String(40), default=None)
    result: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_at: Mapped[str] = mapped_column(String(40), default=utcnow_iso)
    updated_at: Mapped[str] = mapped_column(String(40), default=utcnow_iso)


class Approval(Base):
    __tablename__ = "approvals"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), unique=True)
    status: Mapped[str] = mapped_column(String(16))  # pending | approved | rejected | expired
    requested_by: Mapped[str] = mapped_column(String(80))
    message: Mapped[str] = mapped_column(Text)
    actions: Mapped[list[dict[str, Any]]]
    created_at: Mapped[str] = mapped_column(String(40), default=utcnow_iso)
    expires_at: Mapped[str] = mapped_column(String(40))
    decided_by: Mapped[str | None] = mapped_column(String(80), default=None)
    decided_at: Mapped[str | None] = mapped_column(String(40), default=None)
    comment: Mapped[str] = mapped_column(Text, default="")


class IdempotencyRecord(Base):
    __tablename__ = "idempotency_keys"
    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    tool: Mapped[str] = mapped_column(String(64))
    request_hash: Mapped[str] = mapped_column(String(64))
    response: Mapped[dict[str, Any]]
    created_at: Mapped[str] = mapped_column(String(40), default=utcnow_iso)


class AuditEvent(Base):
    """Append-only: UPDATE/DELETE are blocked by triggers and rows are hash-chained."""

    __tablename__ = "audit_log"
    seq: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ts: Mapped[str] = mapped_column(String(40))
    event_type: Mapped[str] = mapped_column(String(48), index=True)
    actor: Mapped[str] = mapped_column(String(80))
    run_id: Mapped[str | None] = mapped_column(String(40), index=True)
    approval_id: Mapped[str | None] = mapped_column(String(40), index=True)
    entity_id: Mapped[str | None] = mapped_column(String(40), index=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(200))
    payload: Mapped[dict[str, Any]]
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64), unique=True)


#: Tables whose contents are "the ERP". Evals compare these against the expected state.
BUSINESS_MODELS: tuple[type[Base], ...] = (
    Customer, Supplier, InventoryItem, Order, Title, PolicyLimit, PurchaseOrder, PaymentSchedule, Ticket,
)
VOLATILE_COLUMNS = frozenset({"run_id", "approval_id", "created_at"})


def row_to_dict(row: Base, *, exclude: frozenset[str] = VOLATILE_COLUMNS) -> dict[str, Any]:
    """JSON-safe snapshot of a row."""
    out: dict[str, Any] = {}
    for column in row.__table__.columns:
        if column.key not in exclude:
            value = getattr(row, column.key)
            out[column.key] = value.isoformat() if isinstance(value, date) else value
    return out


_SQLITE_TRIGGERS = [
    f"""CREATE TRIGGER IF NOT EXISTS audit_log_no_{op.lower()} BEFORE {op} ON audit_log
        BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END"""
    for op in ("UPDATE", "DELETE")
] + [
    # INSERT OR REPLACE deletes the old row, and SQLite only fires DELETE triggers for that when the
    # *writer's* connection has recursive_triggers on. This one protects against any connection.
    """CREATE TRIGGER IF NOT EXISTS audit_log_no_replace BEFORE INSERT ON audit_log
       WHEN EXISTS (SELECT 1 FROM audit_log WHERE seq = NEW.seq OR hash = NEW.hash)
       BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END"""
]
_POSTGRES_TRIGGERS = [
    """CREATE OR REPLACE FUNCTION audit_log_append_only() RETURNS trigger AS $$
       BEGIN RAISE EXCEPTION 'audit_log is append-only'; END; $$ LANGUAGE plpgsql""",
    """CREATE OR REPLACE TRIGGER audit_log_no_change BEFORE UPDATE OR DELETE ON audit_log
       FOR EACH ROW EXECUTE FUNCTION audit_log_append_only()""",
    """CREATE OR REPLACE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log
       FOR EACH STATEMENT EXECUTE FUNCTION audit_log_append_only()""",
]


class Database:
    def __init__(self, url: str) -> None:
        self.url = url
        self.engine: Engine = self._make_engine(url)

    @staticmethod
    def _make_engine(url: str) -> Engine:
        parsed = make_url(url)
        if parsed.get_backend_name() != "sqlite":
            return create_engine(url, pool_pre_ping=True)
        if not parsed.database or parsed.database == ":memory:":
            raise ValueError("Use a file-based SQLite URL: tool calls run on several connections")
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"timeout": 10})

        @event.listens_for(engine, "connect")
        def _on_connect(dbapi_connection: Any, _record: Any) -> None:
            dbapi_connection.isolation_level = None  # we emit BEGIN ourselves, below
            dbapi_connection.execute("PRAGMA journal_mode=WAL")
            dbapi_connection.execute("PRAGMA synchronous=NORMAL")
            dbapi_connection.execute("PRAGMA foreign_keys=ON")
            dbapi_connection.execute("PRAGMA recursive_triggers=ON")

        @event.listens_for(engine, "begin")
        def _on_begin(connection: Any) -> None:
            # Writers take the lock up front, so read-then-write transactions are serialised.
            write = connection.get_execution_options().get("opsagent_write", False)
            connection.exec_driver_sql("BEGIN IMMEDIATE" if write else "BEGIN")

        return engine

    @property
    def is_postgres(self) -> bool:
        return self.engine.dialect.name == "postgresql"

    def create_schema(self) -> None:
        with self.engine.execution_options(opsagent_write=True).begin() as conn:
            if self.is_postgres:  # several processes may boot at once
                conn.execute(text("SELECT pg_advisory_xact_lock(727001)"))
            Base.metadata.create_all(conn)
            for ddl in _POSTGRES_TRIGGERS if self.is_postgres else _SQLITE_TRIGGERS:
                conn.exec_driver_sql(ddl)

    @contextmanager
    def read(self) -> Iterator[Session]:
        with Session(self.engine) as session:
            yield session

    @contextmanager
    def write(self, *, statement_timeout_s: float | None = None) -> Iterator[Session]:
        """One transaction: commits on success, rolls back on any exception.

        The statement timeout (PostgreSQL only) frees a connection stuck on a lock after its caller left.
        """
        engine = self.engine.execution_options(opsagent_write=True)
        with Session(engine, expire_on_commit=False) as session, session.begin():
            if statement_timeout_s and self.is_postgres:
                milliseconds = str(int(statement_timeout_s * 1000))
                session.execute(select(func.set_config("statement_timeout", milliseconds, True)))
            yield session

    def dispose(self) -> None:
        self.engine.dispose()
