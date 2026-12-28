"""Application service: submit requests, decide approvals, resume runs."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from opentelemetry import trace
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from .. import audit
from ..approvals import ApprovalService, revoke_outstanding
from ..config import Settings
from ..db import Approval, Database, Run, utcnow_iso
from ..execution import RunControl, owned_run
from ..gateway import Fault, ToolGateway
from ..llm.router import ModelRouter, Provider, RoutingConfig
from ..llm.simulated import SimulatedProvider
from ..locks import LockManager, LockTimeout, make_locks
from ..seed import seed_if_empty
from ..tool_client import InProcessToolClient, McpToolClient, ToolClient
from .graph import AgentNodes, Limits, build_graph
from .state import AgentState, RunStatus

tracer = trace.get_tracer("opsagent.service")


class RequestKeyConflict(Exception):
    """The request key was already used for a different request."""


class RunView(BaseModel):
    id: str
    status: RunStatus
    message: str
    requested_by: str
    approval_id: str | None
    created_at: str
    updated_at: str
    result: dict[str, Any]


class AgentService:
    def __init__(
        self, *, db: Database, locks: LockManager, tools: ToolClient, approvals: ApprovalService,
        nodes: AgentNodes, checkpointer: Any, on_close: Callable[[], None] = lambda: None,
    ) -> None:
        self.db = db
        self.locks = locks
        self.tools = tools
        self.approvals = approvals
        self.nodes = nodes
        self.control = nodes.control
        self._graph = build_graph(nodes, checkpointer)
        self._on_close = on_close

    # --- commands ---------------------------------------------------------------------

    def submit(self, message: str, *, requested_by: str, request_key: str | None = None) -> RunView:
        """Start a run. Re-submitting the same request key continues the original run instead.

        That run is usually finished or waiting for a person, and stays as it is. If a crash cut it short,
        the retry picks it up, because nobody else will.
        """
        run_id = f"run_{uuid.uuid4().hex[:16]}"
        key = request_key or run_id
        try:
            with self.db.write() as session:
                session.add(
                    Run(id=run_id, request_key=key, message=message, requested_by=requested_by,
                        status=RunStatus.RUNNING.value, result={})
                )
                session.flush()
                audit.append(session, "run.created", actor=requested_by, run_id=run_id, payload={"message": message})
        except IntegrityError:
            with self.db.read() as session:
                existing = session.scalars(select(Run).where(Run.request_key == key)).one()
                if (existing.message, existing.requested_by) != (message, requested_by):
                    raise RequestKeyConflict(f"request key {key!r} was used for a different request") from None
                run_id = existing.id
            try:
                return self.resume(run_id)
            except LockTimeout:  # not stranded: a worker is still busy with it
                return self.get_run(run_id)
        return self.resume(run_id)

    def decide(
        self, approval_id: str, *, approve: bool, approver: str, seen_digest: str, comment: str = "",
        authenticated: bool = False,
    ) -> RunView:
        """Record a decision, then continue the run. The decision is durable before anything executes."""
        self.approvals.decide(
            approval_id, approve=approve, approver=approver, seen_digest=seen_digest, comment=comment,
            authenticated=authenticated,
        )
        with self.db.read() as session:
            run_id = session.scalars(select(Approval.run_id).where(Approval.id == approval_id)).one()
        return self.resume(run_id)

    def resume(self, run_id: str) -> RunView:
        """Continue a run: new, decided, or interrupted by a crash. A no-op when there is nothing to do."""
        run = self.get_run(run_id)
        if run.status.terminal:
            return run
        with self.locks.hold(f"run:{run_id}", wait_s=30):
            epoch, decision = self.control.claim(run_id)
            snapshot = self._graph.get_state(self._config(run_id, epoch))
            if not snapshot.values:  # not a single checkpoint yet
                state = AgentState(
                    run_id=run_id, message=run.message, requested_by=run.requested_by,
                    request_key=self._request_key(run_id),
                )
                return self._advance(run_id, epoch, state.model_dump(mode="json"))
            if not snapshot.next or (snapshot.interrupts and decision == "pending"):
                return self._sync(run_id, epoch)
            return self._advance(run_id, epoch, Command(resume=True) if snapshot.interrupts else None)

    # --- queries ----------------------------------------------------------------------

    def get_run(self, run_id: str) -> RunView:
        with self.db.read() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise KeyError(run_id)
            return _view(run)

    def list_runs(self, limit: int = 50) -> list[RunView]:
        with self.db.read() as session:
            return [_view(r) for r in session.scalars(select(Run).order_by(Run.created_at.desc()).limit(limit))]

    def close(self) -> None:
        self.tools.close()
        self._on_close()
        self.db.dispose()

    # --- internals --------------------------------------------------------------------

    def _config(self, run_id: str, epoch: int) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": run_id, "epoch": epoch},
            "recursion_limit": self.nodes.limits.recursion_limit,
        }

    def _request_key(self, run_id: str) -> str:
        with self.db.read() as session:
            return session.scalars(select(Run.request_key).where(Run.id == run_id)).one()

    def _advance(self, run_id: str, epoch: int, graph_input: Any) -> RunView:
        with tracer.start_as_current_span("agent.run", attributes={"opsagent.run_id": run_id}) as span:
            self._graph.invoke(graph_input, self._config(run_id, epoch))
            view = self._sync(run_id, epoch)
            span.set_attribute("opsagent.status", view.status.value)
            return view

    def _sync(self, run_id: str, epoch: int) -> RunView:
        """Copy the checkpointed outcome to the queryable ``runs`` row. A terminal one spends the approval."""
        snapshot = self._graph.get_state(self._config(run_id, epoch))
        state = AgentState.model_validate(snapshot.values)
        result = {
            "answer": state.answer,
            "error": state.error.model_dump(mode="json") if state.error else None,
            "steps": [
                {
                    "tool": s.tool, "args": s.args, "attempts": s.attempts,
                    "ok": s.result.ok if s.result else None,
                    "replayed": s.result.replayed if s.result else False,
                    "result": s.result.data if s.result else None,
                }
                for s in state.steps
            ],
            "compensated": state.compensated,
            "tokens": state.tokens_used,
            "usage": [u.model_dump() for u in state.usage],
            "cost_usd_estimate": sum(u.cost_usd for u in state.usage),
        }
        with self.db.write() as session:
            run = owned_run(session, run_id, epoch)
            finished = state.status.terminal and not RunStatus(run.status).terminal
            if run.status != state.status.value or run.result != result:
                run.status, run.approval_id, run.result = state.status.value, state.approval_id, result
                run.updated_at = utcnow_iso()
            if finished:
                revoke_outstanding(session, run, reason=f"run ended: {state.status.value}")
                audit.append(
                    session, "run.finished", actor="agent", run_id=run_id, approval_id=state.approval_id,
                    payload={
                        "status": state.status.value, "error": state.error.code.value if state.error else None,
                        "compensated": state.compensated,
                    },
                )
            return _view(run)


def _view(run: Run) -> RunView:
    return RunView.model_validate(run, from_attributes=True)


def _make_provider(settings: Settings) -> Provider:
    if settings.llm_provider == "anthropic":
        from ..llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider()
    return SimulatedProvider()


def _make_checkpointer(settings: Settings) -> tuple[Any, Callable[[], None]]:
    """Checkpoints live next to the ERP data, so paused runs survive a restart."""
    url = make_url(settings.database_url)
    if url.get_backend_name() == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        connection = sqlite3.connect(f"{url.database}.checkpoints", check_same_thread=False)
        saver = SqliteSaver(connection)
        saver.setup()
        return saver, connection.close

    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        url.set(drivername="postgresql").render_as_string(hide_password=False),
        max_size=10, open=True, kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver, pool.close


def build_service(
    settings: Settings, *, provider: Provider | None = None, faults: list[Fault] | None = None,
    in_memory_checkpoints: bool = False,
) -> AgentService:
    """Wire everything from settings. ``provider`` and ``faults`` are seams for tests and evals."""
    db = Database(settings.database_url)
    db.create_schema()
    seed_if_empty(db)
    locks = make_locks(settings.redis_url)

    tools: ToolClient
    if settings.tool_transport == "mcp":
        if faults:
            raise ValueError("fault injection needs the in-process transport")
        tools = McpToolClient.stdio(settings)
    else:
        gateway = ToolGateway(
            db, locks, settings.business_date, timeout_s=settings.tool_timeout_s, faults=faults or []
        )
        tools = InProcessToolClient(gateway)

    approvals = ApprovalService(
        db, business_date=settings.business_date, ttl_hours=settings.approval_ttl_hours,
        timeout_s=settings.tool_timeout_s,
    )
    nodes = AgentNodes(
        control=RunControl(db), tools=tools, approvals=approvals, business_date=settings.business_date.isoformat(),
        router=ModelRouter(provider or _make_provider(settings), RoutingConfig.load(settings.models_file)),
        limits=Limits(settings.max_steps, settings.token_budget, settings.tool_max_attempts),
    )
    checkpointer, on_close = (
        (InMemorySaver(), lambda: None) if in_memory_checkpoints else _make_checkpointer(settings)
    )
    return AgentService(
        db=db, locks=locks, tools=tools, approvals=approvals, nodes=nodes, checkpointer=checkpointer,
        on_close=on_close,
    )
