"""The same guarantees must hold through the MCP protocol."""

import os
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import PO_REQUEST, REQUESTER, decide
from opsagent.mcp_server import build_server
from opsagent.tool_client import McpToolClient
from opsagent.tools import REGISTRY


@pytest.fixture
def mcp_client(service):
    """A real MCP session against the server object, without a subprocess."""
    client = McpToolClient(build_server(service.tools._gateway))
    yield client
    client.close()


def test_tools_are_published_with_schemas_and_hints(mcp_client):
    tools = {t.name: t for t in mcp_client.list_tools()}
    assert set(tools) == set(REGISTRY)
    for name, spec in REGISTRY.items():
        assert tools[name].annotations.read_only_hint is not spec.is_write
        assert set(tools[name].input_schema["properties"]) == set(spec.input_model.model_fields)
        assert tools[name].output_schema
    assert not any("approve" in name for name in tools)


def test_read_and_errors(mcp_client):
    assert mcp_client.call("get_customer", {"customer_id": "CUST-001"}).data["name"] == "Bluefjord Robotics"
    assert mcp_client.call("get_customer", {"customer_id": "CUST-999"}).error.code == "NOT_FOUND"
    assert mcp_client.call("get_customer", {"customer_id": "nope"}).error.code == "INVALID_ARGUMENT"


def test_external_client_cannot_write(mcp_client, business):
    before = business()
    result = mcp_client.call(
        "open_ticket", {"subject": "Hello", "approval_id": "APR-made-up", "idempotency_key": "made-up-key"}
    )
    assert result.error.code == "APPROVAL_REQUIRED"
    assert business() == before


def test_agent_over_stdio_subprocess(make_service):
    service = make_service(tool_transport="mcp")
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    assert run.status == "awaiting_approval"
    done = decide(service, run.approval_id)
    assert done.status == "completed", done.result
    assert "PO-0003" in done.result["answer"]


def kill_server():
    pids = subprocess.run(
        ["pgrep", "-f", "-P", str(os.getpid()), "opsagent.mcp_server"], capture_output=True, text=True
    ).stdout.split()
    assert pids
    for pid in pids:
        os.kill(int(pid), signal.SIGKILL)


READ = ("get_customer", {"customer_id": "CUST-001"})


def test_session_recovers_when_the_server_dies(make_service):
    service = make_service(tool_transport="mcp")
    assert service.tools.call(*READ).ok
    kill_server()
    # The first call may hit the dead session; the agent's retry policy covers that.
    results = [service.tools.call(*READ) for _ in range(2)]
    assert results[0].ok or results[0].error.retryable
    assert results[1].ok


def test_concurrent_callers_survive_a_dead_server(make_service):
    service = make_service(tool_transport="mcp")
    kill_server()
    started = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: service.tools.call(*READ), range(16)))
    assert all(r.ok or r.error.retryable for r in results)
    assert time.perf_counter() - started < 10  # nobody is left waiting on the session that was replaced
    assert service.tools.call(*READ).ok


def test_a_failed_restart_is_not_permanent(mcp_client):
    server = mcp_client._server
    mcp_client._server = object()  # the server cannot be started for now
    with pytest.raises(RuntimeError):
        mcp_client._reconnect(mcp_client._session)
    failed = mcp_client.call(*READ)
    assert (failed.error.code, failed.error.retryable) == ("UNAVAILABLE", True)
    mcp_client._server = server
    assert mcp_client.call(*READ).ok
    mcp_client.close()
    assert mcp_client.call(*READ).error.code == "UNAVAILABLE"  # closed on purpose: stays closed


def test_a_crash_inside_the_server_is_not_blamed_on_the_arguments(service, mcp_client, monkeypatch):
    monkeypatch.setattr(service.tools._gateway, "call", lambda *_: 1 / 0)
    ticket = {"subject": "Hello", "approval_id": "APR-made-up", "idempotency_key": "made-up-key"}
    assert mcp_client.call("open_ticket", ticket).error.code == "OUTCOME_UNKNOWN"
    assert mcp_client.call(*READ).error.code == "UNAVAILABLE"
    assert mcp_client.call("get_customer", {}).error.code == "INVALID_ARGUMENT"
