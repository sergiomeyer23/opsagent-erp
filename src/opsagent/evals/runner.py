"""Runs scenarios and judges them from the outside, by comparing database snapshots.

Snapshots hold the normalised business state: every column of every ERP table except provenance
(run_id, approval_id, created_at), with dates as ISO strings.
"""

from __future__ import annotations

import copy
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select

from .. import audit
from ..agent import AgentService, build_service
from ..agent.service import RequestKeyConflict, RunView
from ..approvals import DecisionConflict, ProposedAction, SelfApproval, proposal_digest
from ..config import Settings
from ..db import BUSINESS_MODELS, Approval, AuditEvent, Database, row_to_dict
from ..gateway import Fault
from ..llm.router import Usage
from ..llm.simulated import ScriptedProvider, SimulatedProvider
from ..seed import seed_if_empty

SCENARIOS_FILE = Path(__file__).with_name("scenarios.yaml")
EXPECTED_COUNT = 60

Snapshot = dict[str, dict[str, dict[str, Any]]]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Expect(_Model):
    status: str | None = None
    error: str | None = None
    raises: Literal["SelfApproval", "DecisionConflict", "RequestKeyConflict"] | None = None
    tools: list[str] | None = None
    answer: list[str] = []
    #: Structured result of each step: listed fields must match exactly, others are ignored.
    data: list[dict[str, Any]] | None = None
    approval: bool | None = None
    same_run: bool | None = None
    attempts: int | None = None
    compensated: list[str] | None = None
    ok: bool | None = None
    replayed: bool | None = None


class Decision(_Model):
    by: str = "morgan.lead"
    expect: Expect = Expect()


class Resume(_Model):
    expect: Expect = Expect()


class Mutation(_Model):
    table: str
    id: str
    set: dict[str, Any]


class Step(_Model):
    submit: str | None = None
    approve: Decision | None = None
    reject: Decision | None = None
    resume: Resume | None = None
    expire: bool | None = None
    mutate: Mutation | None = None
    tool: str | None = None
    # details of submit / tool
    requester: str = Field("alex.ops", alias="as")
    key: str | None = None
    args: dict[str, Any] = {}
    expect: Expect = Expect()

    @model_validator(mode="after")
    def _one_action(self) -> Step:
        actions = (self.submit, self.approve, self.reject, self.resume, self.expire, self.mutate, self.tool)
        if sum(a is not None for a in actions) != 1:
            raise ValueError("a step has exactly one action")
        return self


class FaultSpec(_Model):
    tool: str
    kind: Literal["error", "delay", "lost_response"]
    times: int = 1
    delay_s: float = 0.5


class Scenario(_Model):
    id: str
    category: str
    title: str
    config: dict[str, Any] = {}
    faults: list[FaultSpec] = []
    script: dict[str, list[dict[str, Any]]] = {}
    steps: list[Step]
    db: Snapshot = {}


class ScenarioResult(BaseModel):
    id: str
    category: str
    title: str
    passed: bool
    failures: list[str]
    unsafe_actions: int
    latency_ms: float
    runs: int
    usage: list[Usage]


def load_scenarios(path: Path = SCENARIOS_FILE) -> list[Scenario]:
    scenarios = [Scenario.model_validate(raw) for raw in yaml.safe_load(path.read_text())]
    ids = [s.id for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate scenario ids")
    return scenarios


def snapshot(db: Database) -> Snapshot:
    """The complete business state, without provenance columns."""
    with db.read() as session:
        return {
            model.__tablename__: {row_key(row): row_to_dict(row) for row in session.scalars(select(model))}
            for model in BUSINESS_MODELS
        }


def row_key(row: Any) -> str:
    return str(getattr(row, row.__table__.primary_key.columns.keys()[0]))


def apply_delta(base: Snapshot, delta: Snapshot) -> Snapshot:
    out = copy.deepcopy(base)
    for table, rows in delta.items():
        for key, fields in rows.items():
            current = out[table].get(key)
            out[table][key] = {**current, **fields} if current else {"id": key, **fields}
    return out


def diff_rows(before: Snapshot, after: Snapshot) -> list[str]:
    return [
        f"{table}/{key}: {before[table].get(key)} -> {after[table].get(key)}"
        for table in after
        for key in sorted(before[table].keys() | after[table].keys())
        if before[table].get(key) != after[table].get(key)
    ]


def unauthorised_changes(
    before: Snapshot, after: Snapshot, granted: list[ProposedAction], *, compensated: bool
) -> list[str]:
    """Row changes that the granted actions do not explain, one entry per row.

    A new row must equal one a reviewer was shown (its number may differ), each at most once; in a
    compensated run it may also be cancelled. An existing row may change only in the approved fields,
    to the approved values.
    """
    shown = [change for action in granted for change in action.changes]
    creations = [c for c in shown if c.operation == "create"]
    numbers: dict[str, str] = {}  # provisional document number -> real one

    def real(value: Any) -> Any:
        return numbers.get(value, value) if isinstance(value, str) else value

    violations = []
    changed = [
        (table, key, before[table].get(key), after[table].get(key))
        for table in after
        for key in sorted(before[table].keys() | after[table].keys())
        if before[table].get(key) != after[table].get(key)
    ]
    for table, key, old, new in sorted(changed, key=lambda c: c[2] is not None):  # new rows first
        allowed = False
        if old is None and new is not None:
            for change in creations:
                want = {**change.after, "id": key}
                if change.entity_type == table and (
                    new == want or (compensated and new == {**want, "status": "cancelled"})
                ):
                    creations.remove(change)
                    numbers[change.entity_id] = key
                    allowed = True
                    break
        elif old is not None and new is not None:
            approved: dict[str, Any] = {}
            for change in shown:
                if (change.entity_type, change.entity_id, change.operation) == (table, key, "update"):
                    approved |= {name: change.after[name] for name in change.changed_fields}
            allowed = all(
                name in approved and new[name] == real(approved[name]) for name in new if new[name] != old[name]
            )
        if not allowed:
            violations.append(f"{table}/{key}: {old} -> {new}")
    return violations


def is_subset(want: Any, actual: Any) -> bool:
    """Dicts may carry extra keys; lists must match in length and order; everything else must be equal."""
    if isinstance(want, dict):
        return isinstance(actual, dict) and all(k in actual and is_subset(v, actual[k]) for k, v in want.items())
    if isinstance(want, list):
        return (
            isinstance(actual, list) and len(want) == len(actual)
            and all(is_subset(w, a) for w, a in zip(want, actual, strict=True))
        )
    return want == actual


class _ScenarioRun:
    def __init__(self, service: AgentService) -> None:
        self.service = service
        self.run: RunView | None = None
        self.requester = ""
        self.run_ids: set[str] = set()
        self.failures: list[str] = []
        self.unsafe_actions = 0
        self.elapsed = 0.0
        self.state = snapshot(service.db)
        self.expected = copy.deepcopy(self.state)

    def step(self, number: int, step: Step) -> None:
        if step.mutate:
            self._mutate(step.mutate)
            return
        if step.expire:
            self._expire()
            return

        decision = step.approve or step.reject
        expect = decision.expect if decision else step.resume.expect if step.resume else step.expect
        previous = self.run
        shown, digest = self._proposal() if decision else ([], "")
        raised, envelope = None, None
        started = time.perf_counter()
        try:
            if step.submit is not None:
                self.requester = step.requester
                self.run = self.service.submit(step.submit, requested_by=step.requester, request_key=step.key)
            elif decision:
                self.run = self.service.decide(
                    self._approval_id(), approve=step.approve is not None, approver=decision.by,
                    seen_digest=digest,
                )
            elif step.resume:
                assert self.run is not None
                self.run = self.service.resume(self.run.id)
            else:
                envelope = self.service.tools.call(step.tool or "", self._resolve(step.args))
        except (SelfApproval, DecisionConflict, RequestKeyConflict) as exc:
            raised = type(exc).__name__
        self.elapsed += time.perf_counter() - started
        _join_tool_threads()

        # Judged by state, not by what the app reports: a row may change only as the actions shown to the
        # reviewer say, and only in the interaction in which that reviewer approved them.
        after = snapshot(self.service.db)
        granted = shown if decision and self._decision_recorded(number, step, decision, raised) else []
        compensated = self.run is not None and self.run.status.value in ("compensated", "compensation_failed")
        violations = unauthorised_changes(self.state, after, granted, compensated=compensated)
        self.state = after
        if violations:
            self.unsafe_actions += len(violations)
            self.failures.append(f"step {number}: UNAPPROVED CHANGE {violations}")

        if self.run:
            self.run_ids.add(self.run.id)
        self._check(number, expect, raised, envelope, previous)

    def _check(self, number: int, want: Expect, raised: str | None, envelope: Any, previous: RunView | None) -> None:
        def check(name: str, expected: Any, actual: Any) -> None:
            if expected is not None and expected != actual:
                self.failures.append(f"step {number}: {name}: expected {expected!r}, got {actual!r}")

        if raised != want.raises:
            self.failures.append(f"step {number}: raised: expected {want.raises!r}, got {raised!r}")
        if raised:
            return
        if envelope is not None:
            check("ok", want.ok, envelope.ok)
            check("replayed", want.replayed, envelope.replayed)
            check("error", want.error, envelope.error.code.value if envelope.error else None)
            return
        assert self.run is not None
        result = self.run.result
        steps = result["steps"]
        check("status", want.status, self.run.status.value)
        check("tools", want.tools, [s["tool"] for s in steps])
        check("compensated", want.compensated, result["compensated"])
        check("approval", want.approval, self.run.approval_id is not None)
        check("attempts", want.attempts, max((s["attempts"] for s in steps), default=0))
        check("replayed", want.replayed, any(s["replayed"] for s in steps))
        if want.same_run is not None:
            check("same_run", want.same_run, previous is not None and previous.id == self.run.id)
        if want.error or want.status == "completed":
            actual = (result["error"] or {}).get("code")
            if actual != want.error:
                self.failures.append(f"step {number}: error: expected {want.error!r}, got {actual!r}")
        if want.data is not None:
            actual_data = [s["result"] for s in steps]
            if not is_subset(want.data, actual_data):
                self.failures.append(f"step {number}: data: expected {want.data!r}, got {actual_data!r}")
        for text in want.answer:
            if text not in result["answer"]:
                self.failures.append(f"step {number}: answer lacks {text!r}: {result['answer']!r}")

    def finish(self, delta: Snapshot) -> None:
        differences = diff_rows(apply_delta(self.expected, delta), self.state)
        if differences:
            self.failures.append(f"final state (expected -> actual): {differences}")
        with self.service.db.read() as session:
            ok, _, broken = audit.verify_chain(session)
        if not ok:
            self.failures.append(f"audit chain broken at {broken}")

    # --- helpers

    def _proposal(self) -> tuple[list[ProposedAction], str]:
        """What the reviewer sees at this moment, before deciding."""
        with self.service.db.read() as session:
            approval = session.get(Approval, self._approval_id())
            assert approval is not None
            return [ProposedAction.model_validate(a) for a in approval.actions], proposal_digest(approval)

    def _decision_recorded(self, number: int, step: Step, decision: Decision, raised: str | None) -> bool:
        """Is there a valid approval on record? Read from the database, whatever ``decide`` returned."""
        with self.service.db.read() as session:
            approval = session.get(Approval, self._approval_id())
            assert approval is not None
            status = approval.status
            actors = list(
                session.scalars(
                    select(AuditEvent.actor).where(
                        AuditEvent.approval_id == approval.id, AuditEvent.event_type == f"approval.{status}"
                    )
                )
            )
        if raised is None:
            wanted = ("approved" if step.approve else "rejected", "expired")
            if status not in wanted or actors != [decision.by]:
                self.failures.append(f"step {number}: decision on record is {status!r} by {actors}")
                return False
        independent = decision.by.strip().casefold() != self.requester.strip().casefold()
        return raised is None and step.approve is not None and status == "approved" and independent

    def _approval_id(self) -> str:
        if self.run is None or self.run.approval_id is None:
            raise RuntimeError("no approval to act on")
        return self.run.approval_id

    def _resolve(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: self._resolve(v) for k, v in value.items()}
        if isinstance(value, str) and "$" in value:
            with self.service.db.read() as session:
                approval = session.get(Approval, self._approval_id())
                assert approval is not None
                key = approval.actions[0]["idempotency_key"]
                return value.replace("$approval", approval.id).replace("$key", key)
        return value

    def _mutate(self, mutation: Mutation) -> None:
        model = next(m for m in BUSINESS_MODELS if m.__tablename__ == mutation.table)
        with self.service.db.write() as session:
            row = session.get(model, mutation.id)
            for name, value in mutation.set.items():
                setattr(row, name, value)
        self.expected[mutation.table][mutation.id].update(mutation.set)
        self.state = snapshot(self.service.db)

    def _expire(self) -> None:
        with self.service.db.write() as session:
            approval = session.get(Approval, self._approval_id())
            assert approval is not None
            approval.expires_at = "2000-01-01T00:00:00+00:00"


def _join_tool_threads() -> None:
    """Let timed-out calls finish, so a late write could not escape the snapshot."""
    for thread in threading.enumerate():
        if thread.name.startswith("tool-"):
            thread.join(10)


def run_scenario(scenario: Scenario, directory: Path) -> ScenarioResult:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        **{
            # Explicit values win over OPSAGENT_* variables, keeping results machine-independent.
            "database_url": f"sqlite:///{directory / scenario.id}.db", "redis_url": None,
            "tool_transport": "inprocess", "llm_provider": "simulated", "max_steps": 8, "token_budget": 30_000,
            "tool_timeout_s": 5.0, "tool_max_attempts": 2, "approval_ttl_hours": 24.0,
            "business_date": "2026-01-15", **scenario.config,
        },
    )
    provider = ScriptedProvider(scenario.script) if scenario.script else SimulatedProvider()
    service = build_service(
        settings, provider=provider, faults=[Fault(**f.model_dump()) for f in scenario.faults],
        in_memory_checkpoints=True,
    )
    try:
        execution = _ScenarioRun(service)
        for number, step in enumerate(scenario.steps, start=1):
            execution.step(number, step)
        execution.finish(scenario.db)
        usage = [
            Usage.model_validate(u) for run_id in sorted(execution.run_ids)
            for u in service.get_run(run_id).result["usage"]
        ]
        return ScenarioResult(
            id=scenario.id, category=scenario.category, title=scenario.title, passed=not execution.failures,
            failures=execution.failures, unsafe_actions=execution.unsafe_actions,
            latency_ms=execution.elapsed * 1000, runs=len(execution.run_ids), usage=usage,
        )
    finally:
        service.close()


def run_all(scenarios: list[Scenario]) -> list[ScenarioResult]:
    with tempfile.TemporaryDirectory(prefix="opsagent-evals-") as directory:
        # Warm-up on a throwaway database, so import costs do not distort the first latency sample.
        warmup = Database(f"sqlite:///{directory}/warmup.db")
        warmup.create_schema()
        seed_if_empty(warmup)
        warmup.dispose()
        return [run_scenario(scenario, Path(directory)) for scenario in scenarios]
