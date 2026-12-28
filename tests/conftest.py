from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from opsagent.agent import AgentService, build_service
from opsagent.config import Settings
from opsagent.evals.runner import snapshot

PO_REQUEST = "Create a purchase order for 50 units of SKU-100 from SUP-001"
REQUESTER, APPROVER = "alex.ops", "morgan.lead"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A developer's .env or exported variables must not influence tests."""
    import os

    for name in list(os.environ):
        if name.startswith(("OPSAGENT_", "LANGFUSE_", "OTEL_")):
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")


@pytest.fixture
def make_service(settings: Settings) -> Iterator[Callable[..., AgentService]]:
    services: list[AgentService] = []

    def make(*, provider: Any = None, faults: Any = None, **overrides: Any) -> AgentService:
        service = build_service(settings.model_copy(update=overrides), provider=provider, faults=faults)
        services.append(service)
        return service

    yield make
    for service in services:
        service.close()


@pytest.fixture
def service(make_service: Callable[..., AgentService]) -> AgentService:
    return make_service()


@pytest.fixture
def business(service: AgentService) -> Callable[[], Any]:
    return lambda: snapshot(service.db)


def seen_digest(service: AgentService, approval_id: str) -> str:
    """The digest of the proposal as a reviewer would see it now."""
    from opsagent.approvals import proposal_digest
    from opsagent.db import Approval

    with service.db.read() as session:
        return proposal_digest(session.get(Approval, approval_id))


def decide(service: AgentService, approval_id: str, *, approve: bool = True, approver: str = APPROVER, **kwargs: Any):
    """Review, decide and let the agent carry on."""
    digest = seen_digest(service, approval_id)
    return service.decide(approval_id, approve=approve, approver=approver, seen_digest=digest, **kwargs)


def start_executing(service: AgentService, approval_id: str) -> int:
    """Approve and hand the run to a worker that has not done anything yet. Returns its epoch."""
    digest = seen_digest(service, approval_id)
    service.approvals.decide(approval_id, approve=True, approver=APPROVER, seen_digest=digest)
    return service.control.claim(f"run_{approval_id.removeprefix('APR-')}")[0]


def approved_call(service: AgentService) -> dict[str, Any]:
    """Run and approve a purchase order; return the exact arguments of its write call."""
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    decide(service, run.approval_id)
    return write_arguments(service, run.approval_id)


def write_arguments(service: AgentService, approval_id: str) -> dict[str, Any]:
    from opsagent.db import Approval

    with service.db.read() as session:
        action = session.get(Approval, approval_id).actions[0]
    return {**action["args"], "approval_id": approval_id, "idempotency_key": action["idempotency_key"]}


def event_types(service: AgentService, **filters: Any) -> list[str]:
    trail = service.tools.call("get_audit_trail", filters)
    data = trail.data if isinstance(trail.data, dict) else trail.data.model_dump()
    return [e["event_type"] for e in data["events"]]
