"""HTTP API and approval UI.

uvicorn --factory opsagent.api:create_app
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError

from . import __version__, audit
from .agent import AgentService, build_service
from .agent.service import RequestKeyConflict, RunView
from .approvals import DecisionConflict, ProposedAction, SelfApproval, proposal_digest
from .auth import Authenticator
from .config import Settings
from .db import Approval, AuditEvent
from .execution import RunSuperseded
from .locks import LockTimeout
from .schemas import AuditEventOut
from .telemetry import configure_telemetry
from .tools import REGISTRY

_INDEX = Path(__file__).parent / "templates" / "index.html"
Name = Annotated[str, Field(min_length=2, max_length=80, pattern=r"\S")]
_DEMO_ONLY = "Demo mode only. Otherwise the identity comes from the bearer token and must not be sent."


class SubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=4000)
    requested_by: Name | None = Field(None, description=_DEMO_ONLY)
    request_key: str | None = Field(None, min_length=8, max_length=128, description="Client idempotency key")


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]
    proposal_digest: str = Field(pattern=r"^[0-9a-f]{64}$", description="As shown by the approval being decided")
    approver: Name | None = Field(None, description=_DEMO_ONLY)
    comment: str = Field("", max_length=1000)


class ApprovalView(BaseModel):
    id: str
    run_id: str
    status: str
    requested_by: str
    message: str
    actions: list[ProposedAction]
    created_at: str
    expires_at: str
    decided_by: str | None
    decided_at: str | None
    comment: str
    proposal_digest: str = Field(description="Send this back with the decision: it proves what was reviewed")


def _approval_view(approval: Approval) -> ApprovalView:
    # Computed from the very row being shown, not copied from a stored value.
    columns = {column.key: getattr(approval, column.key) for column in Approval.__table__.columns}
    return ApprovalView(**columns, proposal_digest=proposal_digest(approval))


class ChainStatus(BaseModel):
    ok: bool
    events: int
    broken_at_seq: int | None


def _service(request: Request) -> AgentService:
    return request.app.state.service


Service = Annotated[AgentService, Depends(_service)]


Authorization = Annotated[str | None, Header()]


def create_app(settings: Settings | None = None, service: AgentService | None = None) -> FastAPI:
    settings = settings or Settings()
    auth = Authenticator(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_telemetry(settings)
        app.state.service = service or build_service(settings)
        yield
        app.state.service.close()

    app = FastAPI(title="OpsAgent ERP", version=__version__, lifespan=lifespan)

    @app.exception_handler(KeyError)
    def _not_found(_: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse({"detail": f"{exc.args[0]} not found"}, status_code=404)

    @app.exception_handler(DecisionConflict)
    @app.exception_handler(RequestKeyConflict)
    def _conflict(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(SelfApproval)
    def _forbidden(_: Request, exc: SelfApproval) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=403)

    @app.exception_handler(LockTimeout)
    @app.exception_handler(RunSuperseded)
    @app.exception_handler(OperationalError)
    def _busy(_: Request, exc: Exception) -> JSONResponse:
        # Nothing is lost: the run is checkpointed, and resuming it settles any write still in doubt.
        return JSONResponse({"detail": "busy or interrupted: retry, or resume the run"}, status_code=503)

    # Endpoints are sync on purpose: FastAPI runs them in a thread pool, and the agent is blocking code.

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(
            _INDEX, media_type="text/html",
            headers={
                "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
            },
        )

    @app.get("/healthz")
    def healthz(svc: Service) -> dict[str, str]:
        with svc.db.read() as session:
            session.execute(text("SELECT 1"))
        return {"status": "ok"}

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "llm_provider": settings.llm_provider, "tool_transport": settings.tool_transport,
            "auth": "demo" if auth.demo else "token",
        }

    @app.get("/api/tools")
    def tools() -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "requires_approval": t.is_write,
             "input_schema": t.input_model.model_json_schema()}
            for t in REGISTRY.values()
        ]

    @app.post("/api/runs", status_code=201)
    def submit(body: SubmitRequest, svc: Service, authorization: Authorization = None) -> RunView:
        requester = auth.identify("requester", authorization, body.requested_by)
        return svc.submit(body.message, requested_by=requester, request_key=body.request_key)

    @app.get("/api/runs")
    def list_runs(svc: Service, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> list[RunView]:
        return svc.list_runs(limit)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, svc: Service) -> RunView:
        return svc.get_run(run_id)

    @app.post("/api/runs/{run_id}/resume")
    def resume(run_id: str, svc: Service, authorization: Authorization = None) -> RunView:
        """Continue a run interrupted by a crash. It cannot bypass a pending approval."""
        auth.require_any(authorization)
        return svc.resume(run_id)

    @app.get("/api/approvals")
    def list_approvals(
        svc: Service, status: Literal["pending", "approved", "rejected", "expired"] | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[ApprovalView]:
        query = select(Approval).order_by(Approval.created_at.desc()).limit(limit)
        if status:
            query = query.where(Approval.status == status)
        with svc.db.read() as session:
            return [_approval_view(a) for a in session.scalars(query)]

    @app.get("/api/approvals/{approval_id}")
    def get_approval(approval_id: str, svc: Service) -> ApprovalView:
        with svc.db.read() as session:
            approval = session.get(Approval, approval_id)
            if approval is None:
                raise KeyError(approval_id)
            return _approval_view(approval)

    @app.post("/api/approvals/{approval_id}/decision")
    def decide(
        approval_id: str, body: DecisionRequest, svc: Service, authorization: Authorization = None
    ) -> RunView:
        approver = auth.identify("approver", authorization, body.approver)
        return svc.decide(
            approval_id, approve=body.decision == "approve", approver=approver, seen_digest=body.proposal_digest,
            comment=body.comment, authenticated=not auth.demo,
        )

    @app.get("/api/audit")
    def audit_trail(
        svc: Service, run_id: str | None = None, entity_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> list[AuditEventOut]:
        """Newest first."""
        query = select(AuditEvent).order_by(AuditEvent.seq.desc()).limit(limit)
        if run_id:
            query = query.where(AuditEvent.run_id == run_id)
        if entity_id:
            query = query.where(AuditEvent.entity_id == entity_id)
        with svc.db.read() as session:
            return [AuditEventOut.model_validate(e, from_attributes=True) for e in session.scalars(query)]

    @app.get("/api/audit/verify")
    def verify_audit(svc: Service) -> ChainStatus:
        with svc.db.read() as session:
            ok, events, broken = audit.verify_chain(session)
        return ChainStatus(ok=ok, events=events, broken_at_seq=broken)

    return app
