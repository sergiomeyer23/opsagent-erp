"""Docker is not required for tests, so the compose file is checked structurally."""

import os
import re
import threading
import time
import uuid
from pathlib import Path

import pytest
import yaml
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

from conftest import REQUESTER, decide
from opsagent import audit
from opsagent.agent import build_service
from opsagent.config import Settings
from opsagent.evals.runner import snapshot

ROOT = Path(__file__).parents[1]


def test_compose_file():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = compose["services"]
    assert {"postgres", "redis", "api"} <= set(services)
    for name, service in services.items():
        assert "image" in service or "build" in service, name
        assert set(service.get("depends_on", {})) <= set(services)
        for volume in service.get("volumes", []):
            assert volume.split(":")[0] in compose["volumes"]
    for dependency, condition in services["api"]["depends_on"].items():
        assert condition == {"condition": "service_healthy"}
        assert "healthcheck" in services[dependency]
    # Without configuration the stack must refuse decisions, not accept them from anyone.
    assert services["api"]["environment"]["OPSAGENT_INSECURE_DEMO_MODE"] == "${OPSAGENT_INSECURE_DEMO_MODE:-false}"
    # Every OPSAGENT_* variable must be a real setting, otherwise it would be ignored silently.
    names = {k.removeprefix("OPSAGENT_").lower() for k in services["api"]["environment"] if k.startswith("OPSAGENT_")}
    assert names <= set(Settings.model_fields)


def test_env_example_matches_settings():
    names = re.findall(r"^# OPSAGENT_(\w+)=", (ROOT / ".env.example").read_text(), re.M)
    assert names and {n.lower() for n in names} <= set(Settings.model_fields)


@pytest.fixture
def postgres_service():
    """Uses a throwaway database, for example TEST_POSTGRES_URL=postgresql+psycopg://user:pw@localhost/postgres"""
    if not os.getenv("TEST_POSTGRES_URL"):
        pytest.skip("set TEST_POSTGRES_URL to run against PostgreSQL")
    admin_url = make_url(os.environ["TEST_POSTGRES_URL"])
    admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    name = f"opsagent_test_{uuid.uuid4().hex[:8]}"
    with admin.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    url = admin_url.set(database=name).render_as_string(hide_password=False)
    services = []

    def make(**overrides):
        services.append(build_service(Settings(database_url=url, redis_url=os.getenv("TEST_REDIS_URL"), **overrides)))
        return services[-1]

    yield make
    for service in services:
        service.close()
    with admin.connect() as connection:
        connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
    admin.dispose()


def test_full_flow_on_postgres(postgres_service):
    service = postgres_service(tool_transport="mcp")
    run = service.submit(
        'Schedule payment for AP-3001 on 2026-01-20 and open a ticket "Notify treasury"', requested_by=REQUESTER
    )
    assert run.status == "awaiting_approval"
    done = decide(service, run.approval_id)
    assert done.status == "completed", done.result
    state = snapshot(service.db)
    assert state["titles"]["AP-3001"]["schedule_id"] == "PS-0002"
    assert "TK-0002" in state["tickets"]
    for sql in ("UPDATE audit_log SET actor = 'x'", "DELETE FROM audit_log", "TRUNCATE audit_log"):
        with pytest.raises(DBAPIError, match="append-only"), service.db.write() as session:
            session.execute(text(sql))
    with service.db.read() as session:
        assert audit.verify_chain(session)[0]


def test_compensation_waits_for_a_write_in_flight_on_postgres(postgres_service):
    """SQLite serialises all writers; here it is the lock on the run that must hold compensation back."""
    service = postgres_service(tool_timeout_s=0.3, tool_max_attempts=1)
    stalled = []

    def stall(_connection):
        if threading.current_thread().name == "tool-create_purchase_order_draft" and not stalled:
            stalled.append(True)
            time.sleep(1.5)

    event.listen(service.db.engine, "commit", stall)
    run = service.submit("Create a purchase order for 50 units of SKU-100 from SUP-001", requested_by=REQUESTER)
    done = decide(service, run.approval_id)
    assert done.result["error"]["code"] == "OUTCOME_UNKNOWN"
    assert (done.status, done.result["compensated"]) == ("compensated", ["PO-0003"])
