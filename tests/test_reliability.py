"""Idempotency, timeouts, compensation, locks, crash recovery."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import fakeredis
import pytest
from sqlalchemy import event, text

from conftest import PO_REQUEST, REQUESTER, approved_call, decide, event_types, start_executing, write_arguments
from opsagent.agent.service import RequestKeyConflict
from opsagent.deadline import CommitGuard
from opsagent.errors import ErrorCode, ToolError
from opsagent.evals.runner import _join_tool_threads, snapshot
from opsagent.execution import RunSuperseded
from opsagent.gateway import Fault
from opsagent.locks import InProcessLocks, LockTimeout, RedisLocks

PO = "create_purchase_order_draft"
BUNDLE = f'{PO_REQUEST} and open a ticket "Track it"'


def approve(service, message=PO_REQUEST):
    run = service.submit(message, requested_by=REQUESTER)
    return decide(service, run.approval_id)


# --- idempotency


def test_replay_returns_original_result(service, business):
    arguments = approved_call(service)
    before = business()
    result = service.tools.call(PO, arguments)
    assert result.ok and result.replayed
    assert result.data.id == "PO-0003"
    assert business() == before
    assert event_types(service).count("write.executed") == 1


def test_concurrent_identical_writes_have_one_effect(service, business):
    """Approve without letting the agent run, then race the approved call against itself."""
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    start_executing(service, run.approval_id)
    arguments = write_arguments(service, run.approval_id)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: service.tools.call(PO, arguments), range(8)))
    assert all(r.ok for r in results)
    assert sorted(r.replayed for r in results) == [False] + [True] * 7
    assert set(business()["purchase_orders"]) == {"PO-0001", "PO-0002", "PO-0003"}
    # The agent then finishes the run on top of the already executed write.
    assert service.resume(run.id).status == "completed"
    assert "PO-0004" not in business()["purchase_orders"]


def test_request_key_deduplicates_runs(service):
    first = service.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")
    again = service.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")
    assert again.id == first.id
    with pytest.raises(RequestKeyConflict):
        service.submit("Show customer CUST-001", requested_by=REQUESTER, request_key="client-key-1")


# --- timeouts


def test_commit_guard_has_one_winner():
    guard = CommitGuard()
    assert guard.abandon()
    with pytest.raises(ToolError) as error:
        guard.claim_commit()
    assert error.value.code is ErrorCode.TIMEOUT
    guard = CommitGuard()
    guard.claim_commit()
    assert not guard.abandon()


def test_write_that_always_times_out_never_lands(make_service):
    service = make_service(tool_timeout_s=0.3, faults=[Fault(PO, "delay", times=2, delay_s=0.6)])
    before = snapshot(service.db)
    done = approve(service)
    _join_tool_threads()  # let the abandoned calls wake up and try to commit
    assert done.status == "failed"
    assert done.result["error"]["code"] == "TIMEOUT"
    assert snapshot(service.db) == before


class StalledCommits:
    """Makes the commits of tool threads hang, like a database that is slow to acknowledge."""

    def __init__(self, service, seconds, times):
        self.left, self.seconds = times, seconds
        event.listen(service.db.engine, "commit", self)

    def __call__(self, _connection):
        if self.left and threading.current_thread().name == f"tool-{PO}":
            self.left -= 1
            time.sleep(self.seconds)


def test_commit_in_progress_is_waited_for(make_service):
    service = make_service(tool_timeout_s=0.4)
    StalledCommits(service, 0.6, times=1)  # beyond the deadline, within the grace period
    done = approve(service)
    assert done.status == "completed"
    assert done.result["steps"][0]["attempts"] == 1


def test_unknown_outcome_is_settled_before_the_run_ends(make_service):
    """The write commits long after its caller gave up: it must be found and undone, not left behind."""
    service = make_service(tool_timeout_s=0.2, tool_max_attempts=1)
    StalledCommits(service, 1.2, times=1)
    done = approve(service)
    state = snapshot(service.db)
    _join_tool_threads()
    assert done.result["error"]["code"] == "OUTCOME_UNKNOWN"
    assert (done.status, done.result["compensated"]) == ("compensated", ["PO-0003"])
    assert snapshot(service.db) == state  # nothing landed afterwards
    assert state["purchase_orders"]["PO-0003"]["status"] == "cancelled"


def test_mcp_client_reports_a_lost_write_as_unknown():
    from opsagent.tool_client import _lost

    assert _lost(PO, "no answer").error.code == "OUTCOME_UNKNOWN"
    assert _lost("get_customer", "no answer").error.code == "UNAVAILABLE"


# --- verification


def test_verifier_reads_the_erp_and_not_just_the_trail(service):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    start_executing(service, run.approval_id)
    assert service.tools.call(PO, write_arguments(service, run.approval_id)).ok
    assert service.control.unmet_postcondition(run.id) is None
    with service.db.write() as session:
        session.execute(text("UPDATE purchase_orders SET total_cents = 1 WHERE id = 'PO-0003'"))
    assert service.control.unmet_postcondition(run.id) == "PO-0003 is not stored as approved (total_cents)"
    done = service.resume(run.id)  # the replayed write looks fine; the stored row does not
    assert (done.status, done.result["error"]["code"]) == ("compensated", "VERIFICATION_FAILED")


# --- compensation


def test_failed_bundle_is_undone_and_audited(make_service):
    service = make_service(faults=[Fault("open_ticket", "error", times=2)])
    done = approve(service, BUNDLE)
    assert (done.status, done.result["compensated"]) == ("compensated", ["PO-0003"])
    state = snapshot(service.db)
    assert state["purchase_orders"]["PO-0003"]["status"] == "cancelled"
    assert "TK-0002" not in state["tickets"]
    assert "compensation.executed" in event_types(service, run_id=done.id)


def test_failed_verification_triggers_compensation(service, monkeypatch):
    unverified = {"status": "failed", "error": None}
    monkeypatch.setattr(service.nodes, "verifier", lambda state: unverified)
    from opsagent.agent.graph import build_graph

    service._graph = build_graph(service.nodes, service._graph.checkpointer)
    assert approve(service).status == "compensated"


def test_uncompensable_step_is_reported(make_service):
    """A cancellation cannot be undone, so losing its response must be escalated."""
    service = make_service(faults=[Fault("cancel_draft", "lost_response", times=2)])
    assert approve(service, "Cancel PO-0001").status == "compensation_failed"


# --- crash recovery


def test_paused_run_survives_restart(make_service):
    first = make_service()
    run = first.submit(PO_REQUEST, requested_by=REQUESTER)
    second = make_service()  # same database file, fresh process state
    assert decide(second, run.approval_id).status == "completed"


def test_resume_after_crash_between_decision_and_execution(make_service):
    first = make_service()
    run = first.submit(PO_REQUEST, requested_by=REQUESTER)
    start_executing(first, run.approval_id)  # ...and the process dies here
    second = make_service()
    assert second.resume(run.id).status == "completed"
    assert second.resume(run.id).status == "completed"  # harmless when finished
    assert event_types(second, run_id=run.id).count("write.executed") == 1
    assert event_types(second, run_id=run.id).count("run.finished") == 1


class Crash(Exception):
    """Stands in for the process dying: whatever was committed stays, nothing after it happens."""


def crash_after(monkeypatch, owner, name):
    """Let ``owner.name`` commit its work and die before the graph can checkpoint the result."""
    original = getattr(owner, name)

    def dying(*args, **kwargs):
        original(*args, **kwargs)
        raise Crash

    monkeypatch.setattr(owner, name, dying)


def test_retrying_a_request_continues_a_run_that_never_started(make_service, monkeypatch):
    first = make_service()
    crash_after(monkeypatch, first.control, "claim")
    with pytest.raises(Crash):
        first.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")
    second = make_service()
    [stranded] = second.list_runs()
    assert (stranded.status, stranded.approval_id) == ("running", None)
    again = second.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")
    assert (again.id, again.status) == (stranded.id, "awaiting_approval")
    assert decide(second, again.approval_id).status == "completed"


def test_retrying_a_request_continues_an_approved_run_but_never_approves_one(make_service):
    first = make_service()
    run = first.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")
    second = make_service()
    pending = second.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")
    assert (pending.id, pending.status) == (run.id, "awaiting_approval")
    start_executing(first, run.approval_id)  # ...and the process dies here
    assert second.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1").status == "completed"
    assert event_types(second, run_id=run.id).count("write.executed") == 1


def test_retrying_a_request_that_is_still_being_worked_on_reports_it(service, monkeypatch):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")

    def busy(name, **_):
        raise LockTimeout(name)

    monkeypatch.setattr(service.locks, "hold", busy)
    again = service.submit(PO_REQUEST, requested_by=REQUESTER, request_key="client-key-1")
    assert (again.id, again.status) == (run.id, "awaiting_approval")


@pytest.mark.parametrize(("approve_it", "outcome"), [(True, "completed"), (False, "rejected")])
def test_decision_made_before_the_gate_was_reached_is_honoured(make_service, monkeypatch, approve_it, outcome):
    """The approval was filed, but the crash came before the graph paused for it."""
    first = make_service()
    crash_after(monkeypatch, first.approvals, "request")
    with pytest.raises(Crash):
        first.submit(PO_REQUEST, requested_by=REQUESTER)
    second = make_service()
    [run] = second.list_runs()
    done = decide(second, f"APR-{run.id.removeprefix('run_')}", approve=approve_it)
    assert done.status == outcome


def test_resume_after_finished_compensation_does_not_repeat_it(make_service, monkeypatch):
    first = make_service(faults=[Fault("open_ticket", "error", times=2)])
    crash_after(monkeypatch, first.control, "finish_compensation")
    with pytest.raises(Crash):
        approve(first, BUNDLE)
    second = make_service()
    [run] = second.list_runs()
    done = second.resume(run.id)
    assert (done.status, done.result["compensated"]) == ("compensated", ["PO-0003"])
    events = event_types(second)
    assert "write.denied" not in events
    assert events.count("compensation.executed") == events.count("compensation.finished") == 1


# --- fencing


def test_superseded_worker_can_neither_continue_nor_compensate(service):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    stale = start_executing(service, run.approval_id)
    current, _ = service.control.claim(run.id)
    assert current == stale + 1
    for action in (service.control.check, service.control.begin_compensation, service.control.finish_compensation):
        with pytest.raises(RunSuperseded):
            action(run.id, stale)
    with pytest.raises(RunSuperseded):
        service._sync(run.id, stale)
    assert service.get_run(run.id).status == "running"


def test_takeover_mid_step_stops_the_first_worker(service, monkeypatch):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    call, taken = service.tools.call, []

    def interrupted(tool, arguments):
        result = call(tool, arguments)
        if tool == PO and not taken:
            taken.append(service.control.claim(run.id))  # our lease expired and someone else moved in
        return result

    monkeypatch.setattr(service.tools, "call", interrupted)
    with pytest.raises(RunSuperseded):
        decide(service, run.approval_id)
    assert service.resume(run.id).status == "completed"
    assert event_types(service, run_id=run.id).count("write.executed") == 1


# --- locks


def test_redis_lease_is_renewed_while_held():
    client = fakeredis.FakeRedis()
    locks = RedisLocks(client, ttl_s=0.3)
    with locks.hold("run"):
        time.sleep(0.8)  # well past the original lease
        with pytest.raises(LockTimeout), RedisLocks(client, ttl_s=0.3).hold("run", wait_s=0.05):
            pass
    with locks.hold("run", wait_s=0.05):
        pass


def test_lost_redis_lease_is_not_stolen_back():
    client = fakeredis.FakeRedis()
    with RedisLocks(client, ttl_s=0.3).hold("run"):
        client.set("opsagent:lock:run", "someone-else", px=60_000)
        time.sleep(0.25)
    assert client.get("opsagent:lock:run") == b"someone-else"
    assert client.pttl("opsagent:lock:run") > 50_000  # neither extended with our TTL nor deleted


@pytest.fixture(params=["in_process", "redis"])
def locks(request):
    if request.param == "in_process":
        return InProcessLocks()
    return RedisLocks(fakeredis.FakeRedis())


def test_locks_are_exclusive_and_released(locks):
    inside, peak = 0, 0

    def work():
        nonlocal inside, peak
        with locks.hold("same", wait_s=5):
            inside += 1
            peak = max(peak, inside)
            time.sleep(0.02)
            inside -= 1

    threads = [threading.Thread(target=work) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert peak == 1
    with locks.hold("same", wait_s=0.1):
        with pytest.raises(LockTimeout), locks.hold("same", wait_s=0.1):
            pass
        with locks.hold("other", wait_s=0.1):
            pass
