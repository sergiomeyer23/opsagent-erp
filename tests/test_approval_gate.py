"""No write without a recorded human decision, whoever asks."""

import pytest
from sqlalchemy import text

from conftest import (
    PO_REQUEST,
    REQUESTER,
    approved_call,
    decide,
    event_types,
    seen_digest,
    start_executing,
    write_arguments,
)
from opsagent.approvals import DecisionConflict, ProposalChanged, SelfApproval
from opsagent.db import Approval
from opsagent.errors import ToolError
from opsagent.gateway import Fault

PO = "create_purchase_order_draft"


def test_write_pauses_then_executes_exactly_what_was_shown(service, business):
    before = business()
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    assert run.status == "awaiting_approval"
    assert business() == before

    done = decide(service, run.approval_id, comment="ok")
    assert done.status == "completed"
    created = business()["purchase_orders"]["PO-0003"]
    assert (created["status"], created["total_cents"]) == ("draft", 225_000)
    assert event_types(service, run_id=run.id) == [
        "run.created", "approval.requested", "approval.approved", "write.executed", "run.finished",
    ]


def test_rejection_changes_nothing(service, business):
    before = business()
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    assert decide(service, run.approval_id, approve=False).status == "rejected"
    assert business() == before
    assert "approval.rejected" in event_types(service, run_id=run.id)


def test_a_decision_is_final(service):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    decide(service, run.approval_id, approve=False)
    with pytest.raises(DecisionConflict):
        decide(service, run.approval_id)


def test_requester_cannot_decide(service):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    with pytest.raises(SelfApproval):
        decide(service, run.approval_id, approver=f" {REQUESTER.upper()} ")
    assert service.get_run(run.id).status == "awaiting_approval"


@pytest.mark.parametrize("rejected", [False, True])
def test_direct_tool_call_is_denied_unless_approved(service, business, rejected):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    if rejected:
        decide(service, run.approval_id, approve=False)
    before = business()
    result = service.tools.call(PO, write_arguments(service, run.approval_id))
    assert result.error.code == "APPROVAL_REQUIRED"
    assert business() == before
    assert "write.denied" in event_types(service)


def test_flipping_the_status_column_is_not_an_approval(service):
    """The gateway wants the decision in the append-only trail, not just a mutable flag."""
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    with service.db.write() as session:
        session.execute(text("UPDATE approvals SET status = 'approved'"))
    result = service.tools.call(PO, write_arguments(service, run.approval_id))
    assert result.error.code == "APPROVAL_REQUIRED"
    assert "audit trail" in result.error.message


def test_editing_approved_actions_voids_the_approval(service):
    arguments = approved_call(service)
    with service.db.write() as session:
        approval = session.get(Approval, arguments["approval_id"])
        approval.actions = [{**approval.actions[0], "tool": "open_ticket"}]
    assert service.tools.call(PO, arguments).error.code == "APPROVAL_REQUIRED"


@pytest.mark.parametrize(
    "change",
    [{"lines": [{"sku": "SKU-100", "quantity": 51}]}, {"idempotency_key": "another-key"}, {"note": "sneaky"}],
)
def test_approval_covers_only_the_exact_call(service, change):
    arguments = approved_call(service)
    assert service.tools.call(PO, arguments | change).error.code == "APPROVAL_MISMATCH"


def test_compensation_rights_end_with_the_run(service):
    arguments = approved_call(service)
    result = service.tools.call(
        "cancel_draft",
        {"draft_id": "PO-0003", "reason": "late cancel", "approval_id": arguments["approval_id"],
         "idempotency_key": f"comp:{arguments['idempotency_key']}"},
    )
    assert result.error.code == "APPROVAL_MISMATCH"


def test_preview_leaves_no_trace(service, business):
    before = business()
    preview = service.approvals.preview(
        [("prepare_payment_schedule", {"title_ids": ["AP-3001"], "pay_on": "2026-01-20"}, "preview-key")]
    )
    assert business() == before
    changes = {c.entity_type: c for c in preview[0].changes}
    assert changes["titles"].before["schedule_id"] is None
    assert changes["titles"].after["schedule_id"] == changes["payment_schedules"].entity_id
    assert changes["titles"].changed_fields == ["schedule_id"]


def refusals(service, event_type):
    events = service.tools.call("get_audit_trail", {}).data.events
    return [(e.run_id, e.approval_id, e.payload["code"]) for e in events if e.event_type == event_type]


def test_refused_writes_are_traceable_to_their_run(service):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    arguments = write_arguments(service, run.approval_id)
    service.tools.call(PO, arguments)  # not approved yet
    service.tools.call(PO, arguments | {"approval_id": "APR-made-up"})  # belongs to no run
    assert refusals(service, "write.denied") == [
        (run.id, run.approval_id, "APPROVAL_REQUIRED"), (None, "APR-made-up", "APPROVAL_REQUIRED"),
    ]
    start_executing(service, run.approval_id)
    with service.db.write() as session:
        session.execute(text("UPDATE inventory SET unit_cost_cents = unit_cost_cents + 1"))
    assert service.tools.call(PO, arguments).error.code == "STALE_APPROVAL"
    assert refusals(service, "write.failed") == [(run.id, run.approval_id, "STALE_APPROVAL")]


# --- an approval is spent when its run stops executing

BUNDLE = f'{PO_REQUEST} and open a ticket "Track it"'


def test_leftover_action_is_revoked_when_the_run_compensates(make_service):
    service = make_service(faults=[Fault("open_ticket", "error", times=2)])
    run = service.submit(BUNDLE, requested_by=REQUESTER)
    assert decide(service, run.approval_id).status == "compensated"
    with service.db.read() as session:
        order, ticket = session.get(Approval, run.approval_id).actions


    def call(action):
        control = {"approval_id": run.approval_id, "idempotency_key": action["idempotency_key"]}
        return service.tools.call(action["tool"], action["args"] | control)

    result = call(ticket)
    assert result.error.code == "RUN_NOT_ACTIVE"
    assert "approval.revoked" in event_types(service, run_id=run.id)
    # The write that did run can still be replayed: same answer, no new effect.
    assert call(order).replayed


def test_revocation_outlives_the_status_column(make_service):
    service = make_service(faults=[Fault(PO, "error", times=2)])
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    assert decide(service, run.approval_id).status == "failed"
    with service.db.write() as session:
        session.execute(text("UPDATE runs SET status = 'running'"))
    assert service.tools.call(PO, write_arguments(service, run.approval_id)).error.code == "RUN_NOT_ACTIVE"


def test_approved_action_waits_for_a_worker(service):
    """Between the decision and the agent picking it up, nobody else can execute the action."""
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    service.approvals.decide(
        run.approval_id, approve=True, approver="morgan.lead", seen_digest=seen_digest(service, run.approval_id)
    )
    assert service.tools.call(PO, write_arguments(service, run.approval_id)).error.code == "RUN_NOT_ACTIVE"


def test_compensation_must_be_the_exact_derived_call(service):
    from opsagent.approvals import compensation_call

    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    epoch = start_executing(service, run.approval_id)
    arguments = write_arguments(service, run.approval_id)
    assert service.tools.call(PO, arguments).ok
    service.control.begin_compensation(run.id, epoch)
    undo = compensation_call(run_id=run.id, entity_id="PO-0003", key=arguments["idempotency_key"])
    undo["approval_id"] = run.approval_id
    for change in ({"reason": "Because I say so"}, {"draft_id": "PO-0001"}, {"idempotency_key": "comp:something"}):
        assert service.tools.call("cancel_draft", undo | change).error.code == "APPROVAL_MISMATCH"
    assert service.tools.call("cancel_draft", undo).ok


# --- the decision is bound to the proposal


@pytest.mark.parametrize("column", ["actions", "requested_by", "message"])
def test_proposal_changed_after_the_request_cannot_be_decided(service, column):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    with service.db.write() as session:
        approval = session.get(Approval, run.approval_id)
        if column == "actions":
            args = {**approval.actions[0]["args"], "note": "swapped"}
            approval.actions = [{**approval.actions[0], "args": args}]
        else:
            setattr(approval, column, "something else")
    with pytest.raises(ProposalChanged, match="originally requested"):
        decide(service, run.approval_id)  # even though the reviewer saw the changed version
    assert service.approvals.status(run.approval_id) == "pending"


def test_decision_needs_the_digest_the_reviewer_saw(service):
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    with pytest.raises(ProposalChanged, match="not the proposal you reviewed"):
        service.decide(run.approval_id, approve=True, approver="morgan.lead", seen_digest="0" * 64)


# --- previews


def test_two_irreversible_actions_are_refused(service, business):
    before = business()
    run = service.submit("Cancel PO-0001 and cancel PS-0001", requested_by=REQUESTER)
    assert (run.status, run.approval_id) == ("blocked", None)
    assert "cannot be undone" in run.result["error"]["message"]
    assert business() == before


def test_slow_preview_hits_a_deadline_and_leaves_no_trace(make_service, monkeypatch):
    import dataclasses
    import functools
    import time

    from opsagent.evals.runner import _join_tool_threads, snapshot
    from opsagent.tools import REGISTRY

    spec = REGISTRY[PO]

    @functools.wraps(spec.handler)
    def slow(*args):
        out = spec.handler(*args)
        time.sleep(0.6)
        return out

    monkeypatch.setitem(REGISTRY, PO, dataclasses.replace(spec, handler=slow))
    service = make_service(tool_timeout_s=0.2)
    before = snapshot(service.db)
    action = (PO, {"supplier_id": "SUP-001", "lines": [{"sku": "SKU-100", "quantity": 1}]}, "preview-key")
    started = time.perf_counter()
    with pytest.raises(ToolError) as error:
        service.approvals.preview([action])
    assert error.value.code == "TIMEOUT"
    assert time.perf_counter() - started < 0.5
    _join_tool_threads()
    assert snapshot(service.db) == before
    run = service.submit(PO_REQUEST, requested_by=REQUESTER)
    assert (run.status, run.result["error"]["code"], run.approval_id) == ("failed", "TIMEOUT", None)
