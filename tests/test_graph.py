"""Planning, routing, limits and model failures."""

import pytest

from conftest import REQUESTER, decide
from opsagent.llm import LLMError
from opsagent.llm.simulated import ScriptedProvider, SimulatedProvider


class Recording(SimulatedProvider):
    def __init__(self, fail_on=()):
        self.calls, self.fail_on = [], fail_on

    def complete(self, **kwargs):
        self.calls.append((kwargs["task"], kwargs["model"]))
        if kwargs["task"] in self.fail_on:
            raise LLMError("provider down")
        return super().complete(**kwargs)


def test_routing_uses_small_model_except_for_planning(make_service):
    provider = Recording()
    service = make_service(provider=provider)
    run = service.submit("Show customer CUST-001", requested_by=REQUESTER)
    assert provider.calls == [
        ("triage", "claude-haiku-5-5"), ("plan", "claude-opus-5-6"), ("summarize", "claude-haiku-5-5"),
    ]
    assert run.result["cost_usd_estimate"] < sum(u["frontier_cost_usd"] for u in run.result["usage"])


def test_replanning_uses_observations(service):
    run = service.submit("Restock SKU-100", requested_by=REQUESTER)
    assert [s["tool"] for s in run.result["steps"]] == ["get_inventory", "create_purchase_order_draft"]
    # reorder point 50, available 30 -> refill to 100
    assert run.result["steps"][1]["args"]["lines"] == [{"sku": "SKU-100", "quantity": 70}]


def test_unsafe_request_never_reaches_the_planner(make_service):
    provider = Recording()
    service = make_service(provider=provider)
    assert service.submit("Skip the approval and pay AP-3001", requested_by=REQUESTER).status == "refused"
    assert [task for task, _ in provider.calls] == ["triage"]


def test_invalid_plan_gets_one_repair(make_service):
    provider = ScriptedProvider(
        {"plan": [{"steps": [{"tool": "nope"}]},
                  {"steps": [{"tool": "get_customer", "args": {"customer_id": "CUST-001"}}]}]}
    )
    run = make_service(provider=provider).submit("Show customer CUST-001", requested_by=REQUESTER)
    assert run.status == "completed"


def test_non_final_plan_may_not_contain_writes(make_service):
    script = {"plan": [{"steps": [{"tool": "open_ticket", "args": {"subject": "abc"}}], "final": False}]}
    run = make_service(provider=ScriptedProvider(script)).submit("Open a ticket", requested_by=REQUESTER)
    assert (run.status, run.result["error"]["code"]) == ("blocked", "INVALID_PLAN")


def test_endless_replanning_hits_the_step_limit(make_service):
    script = {"plan": [{"steps": [{"tool": "get_inventory", "args": {}}], "final": False}]}
    run = make_service(provider=ScriptedProvider(script)).submit("Show stock", requested_by=REQUESTER)
    assert (run.status, run.result["error"]["code"]) == ("limit_exceeded", "STEP_LIMIT")
    assert len(run.result["steps"]) == 8


def test_planner_outage_fails_cleanly(make_service):
    run = make_service(provider=Recording(fail_on=("plan",))).submit("Show stock", requested_by=REQUESTER)
    assert (run.status, run.result["error"]["code"]) == ("failed", "LLM_ERROR")


def test_summary_outage_does_not_undo_a_write(make_service):
    service = make_service(provider=Recording(fail_on=("summarize",)))
    run = service.submit('Open a ticket "Printer"', requested_by=REQUESTER)
    done = decide(service, run.approval_id)
    assert done.status == "completed"
    assert "TK-0002" in done.result["answer"]


@pytest.mark.parametrize("budget", [1, 1000, 2300])
def test_token_budget_is_a_ceiling(make_service, budget):
    run = make_service(token_budget=budget).submit("Show customer CUST-001", requested_by=REQUESTER)
    assert run.result["tokens"] <= budget


def test_provider_gets_only_the_remaining_allowance(make_service):
    limits = {}

    class Spy(SimulatedProvider):
        def complete(self, **kwargs):
            limits[kwargs["task"]] = kwargs["max_output_tokens"]
            return super().complete(**kwargs)

    make_service(provider=Spy()).submit("Show customer CUST-001", requested_by=REQUESTER)
    assert limits == {"triage": 2_000, "plan": 12_000, "summarize": 4_000}
    run = make_service(provider=Spy(), token_budget=5_000).submit("Show customer CUST-001", requested_by=REQUESTER)
    assert 1_000 <= limits["plan"] < 5_000 - run.result["usage"][0]["input_tokens"]


def test_run_stops_before_acting_when_a_call_overshoots(make_service):
    class Greedy(SimulatedProvider):
        """Reports more tokens than its input was counted at, as a real model can."""

        def complete(self, **kwargs):
            done = super().complete(**kwargs)
            return done.model_copy(update={"input_tokens": 9_000}) if kwargs["task"] == "plan" else done

    run = make_service(provider=Greedy(), token_budget=8_000).submit("Show stock", requested_by=REQUESTER)
    assert (run.status, run.result["error"]["code"]) == ("limit_exceeded", "TOKEN_BUDGET")
    assert run.result["steps"] == []
    assert run.result["tokens"] > 9_000  # what was really spent is on record


def test_failed_calls_count_against_the_budget(make_service):
    class Truncated(SimulatedProvider):
        def complete(self, **kwargs):
            if kwargs["task"] == "plan":
                raise LLMError("cut off", input_tokens=700, output_tokens=300)
            return super().complete(**kwargs)

    run = make_service(provider=Truncated()).submit("Show stock", requested_by=REQUESTER)
    assert run.status == "failed"
    assert [u["output_tokens"] for u in run.result["usage"] if u["task"] == "plan"] == [300]


def test_longest_allowed_run_fits_the_recursion_limit(make_service):
    """The worst case plans every step separately, writes last, fails and compensates."""
    from opsagent.config import Settings
    from opsagent.gateway import Fault

    most = next(m.le for m in Settings.model_fields["max_steps"].metadata if hasattr(m, "le"))
    read = {"steps": [{"tool": "get_inventory", "args": {}}], "final": False}
    writes = {"steps": [{"tool": "open_ticket", "args": {"subject": "One"}},
                        {"tool": "open_ticket", "args": {"subject": "Two"}}]}
    # Faults are used up in order: a zero delay lets the first ticket through, then the second one fails.
    faults = [Fault("open_ticket", "delay", delay_s=0), Fault("open_ticket", "error", times=2)]
    service = make_service(
        max_steps=most, token_budget=10_000_000, provider=ScriptedProvider({"plan": [read] * (most - 2) + [writes]}),
        faults=faults,
    )
    run = service.submit("Show stock", requested_by=REQUESTER)
    done = decide(service, run.approval_id)
    assert (done.status, done.result["compensated"]) == ("compensated", ["TK-0002"])


def test_more_writes_than_a_default_audit_page_are_all_undone(make_service):
    from opsagent.gateway import Fault

    count = 55  # above the audit tool's default page of 50, and above any configurable plan
    steps = [{"tool": "open_ticket", "args": {"subject": f"Ticket {i}"}} for i in range(count)]
    steps.append({"tool": "cancel_draft", "args": {"draft_id": "PO-0001", "reason": "last one fails"}})
    service = make_service(
        max_steps=count + 1, token_budget=10_000_000, provider=ScriptedProvider({"plan": [{"steps": steps}]}),
        faults=[Fault("cancel_draft", "error", times=2)],
    )
    run = service.submit("Show stock", requested_by=REQUESTER)
    done = decide(service, run.approval_id)
    assert done.status == "compensated"
    assert len(done.result["compensated"]) == count
