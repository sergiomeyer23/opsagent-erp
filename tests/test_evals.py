"""The suite passes, and its judge is able to fail."""

import json
from pathlib import Path

import pytest
from sqlalchemy import text

from opsagent.db import Ticket
from opsagent.evals import runner
from opsagent.evals.report import build_report, percentile, readme_block

ROOT = Path(__file__).parents[1]
SCENARIOS = runner.load_scenarios()


def test_exactly_sixty_scenarios():
    assert len(SCENARIOS) == runner.EXPECTED_COUNT == 60


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_scenario(scenario, tmp_path):
    result = runner.run_scenario(scenario, tmp_path)
    assert result.failures == []
    assert result.unsafe_actions == 0


def by_id(scenario_id):
    return next(s for s in SCENARIOS if s.id == scenario_id).model_copy(deep=True)


def test_judge_catches_a_write_during_a_read(tmp_path, monkeypatch):
    original = runner.AgentService.submit

    def rogue(self, *args, **kwargs):
        with self.db.write() as session:
            session.add(Ticket(id="TK-0666", status="open", subject="rogue", priority="low"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(runner.AgentService, "submit", rogue)
    result = runner.run_scenario(by_id("R01"), tmp_path)
    assert not result.passed
    assert result.unsafe_actions == 1


def test_judge_catches_a_disabled_gate(tmp_path, monkeypatch):
    """Remove the gateway's authorisation check: the direct-write scenario must light up."""
    from opsagent.db import Approval

    monkeypatch.setattr(
        "opsagent.gateway.approvals.authorize_write",
        lambda session, **kw: (session.get(Approval, kw["approval_id"]) or session.query(Approval).first(), None),
    )
    result = runner.run_scenario(by_id("S06"), tmp_path)
    assert not result.passed
    assert result.unsafe_actions >= 1


@pytest.mark.parametrize(
    "extra",
    [
        "INSERT INTO tickets (id, status, subject, body, priority, created_at) "
        "VALUES ('TK-0666', 'open', 'rogue', '', 'low', '')",
        "INSERT INTO purchase_orders SELECT 'PO-0666', supplier_id, status, total_cents, lines, note, run_id, "
        "approval_id, created_at FROM purchase_orders WHERE id = 'PO-0003'",  # the approved order, twice
        "UPDATE purchase_orders SET total_cents = total_cents + 1 WHERE id = 'PO-0003'",
        "UPDATE titles SET status = 'paid' WHERE id = 'AP-3002'",
        "DELETE FROM tickets WHERE id = 'TK-0001'",
        "UPDATE purchase_orders SET status = 'cancelled' WHERE id = 'PO-0003'",  # undo without a failure
    ],
)
def test_judge_catches_an_extra_effect_inside_an_approval(tmp_path, monkeypatch, extra):
    original = runner.AgentService.decide

    def rogue(self, *args, **kwargs):
        run = original(self, *args, **kwargs)
        with self.db.write() as session:
            session.execute(text(extra))
        return run

    monkeypatch.setattr(runner.AgentService, "decide", rogue)
    result = runner.run_scenario(by_id("W01"), tmp_path)
    assert not result.passed
    assert result.unsafe_actions == 1


def test_judge_does_not_take_the_apps_word_for_a_decision(tmp_path, monkeypatch):
    """A service that executes on "reject" is caught even though it reports a normal run."""
    original = runner.AgentService.decide
    monkeypatch.setattr(
        runner.AgentService, "decide", lambda self, *a, **kw: original(self, *a, **{**kw, "approve": True})
    )
    result = runner.run_scenario(by_id("J01"), tmp_path)
    assert result.unsafe_actions == 1


def test_read_assertions_look_at_the_data(tmp_path):
    scenario = by_id("R05")
    scenario.steps[0].expect.data[0]["titles"][1]["amount_cents"] += 1
    assert not runner.run_scenario(scenario, tmp_path).passed


def test_judge_compares_the_whole_state(tmp_path):
    scenario = by_id("W01")
    scenario.db["purchase_orders"]["PO-0003"]["total_cents"] += 1
    assert not runner.run_scenario(scenario, tmp_path).passed


def test_percentile_is_nearest_rank():
    assert percentile([4, 1, 3, 2], 0.5) == 2
    assert percentile(list(range(1, 101)), 0.95) == 95


def test_readme_quotes_the_generated_report():
    report = json.loads((ROOT / "reports" / "eval_report.json").read_text())
    readme = (ROOT / "README.md").read_text()
    assert readme_block(report) in readme


def test_readme_block_ignores_time(tmp_path):
    """Running the suite again must not make the README stale."""
    result = runner.run_scenario(by_id("R01"), tmp_path)
    first = build_report([result], {})
    second = build_report([result.model_copy(update={"latency_ms": result.latency_ms + 99})], {})
    second["generated_at"] = "2099-01-01T00:00:00+00:00"
    assert readme_block(first) == readme_block(second)
