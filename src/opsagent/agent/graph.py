"""LangGraph state machine.

    triage -> planner -> executor -> (planner | propose -> approval_gate -> executor) -> verifier -> responder
                                  \\-> compensator -> responder

The graph sequences the work and pauses for people. It is *not* the security boundary: the gateway
independently refuses any write without a recorded approval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from opentelemetry import trace
from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import OperationalError

from ..approvals import ApprovalService
from ..errors import BUSINESS_ERRORS, ErrorCode, ToolError
from ..execution import RunControl
from ..gateway import describe_validation_error
from ..llm import LLMError, ModelRouter, PlannerOutput, SummaryOutput, TriageOutput, Usage, prompts
from ..llm.router import Task
from ..llm.simulated import simulate_summary
from ..schemas import ToolFailure
from ..tool_client import ToolClient
from ..tools import REGISTRY
from .state import AgentState, PlanStep, RunStatus

tracer = trace.get_tracer("opsagent.agent")

Update = dict[str, Any]

#: Output tokens per task: (least worth asking for, most ever allowed). Thinking tokens count as output.
_OUTPUT_TOKENS: dict[Task, tuple[int, int]] = {
    "triage": (256, 2_000), "plan": (1_000, 12_000), "summarize": (256, 4_000),
}


@dataclass(frozen=True)
class Limits:
    max_steps: int
    token_budget: int
    tool_max_attempts: int

    @property
    def recursion_limit(self) -> int:
        """Most node transitions a run can make: at worst each step is planned separately, plus the fixed nodes."""
        return 2 * self.max_steps + 10


class _BudgetExceeded(Exception):
    pass


class _InvalidPlan(Exception):
    pass


def _fail(code: ErrorCode, message: str) -> ToolFailure:
    return ToolFailure(code=code, message=message)


class AgentNodes:
    def __init__(
        self, *, control: RunControl, tools: ToolClient, approvals: ApprovalService, router: ModelRouter,
        limits: Limits, business_date: str,
    ) -> None:
        self.control = control
        self.tools = tools
        self.approvals = approvals
        self.router = router
        self.limits = limits
        self.business_date = business_date

    # --- LLM access -------------------------------------------------------------------

    def _ask(
        self, state: AgentState, usage: list[Usage], task: Task, system: str, prompt: str, schema: type[BaseModel]
    ) -> Any:
        """Call a model within the run's token budget and record what it used.

        The output allowance is reserved up front and enforced by the provider. If the call still used
        more than was left, the run stops here, before acting on the answer.
        """
        budget, spent = self.limits.token_budget, sum(u.input_tokens + u.output_tokens for u in usage)
        least, most = _OUTPUT_TOKENS[task]
        needed = self.router.count_input_tokens(task, system=system, prompt=prompt, schema=schema) + least
        if spent + needed > budget:
            raise _BudgetExceeded(f"token budget of {budget} would be exceeded ({spent} used, {needed} needed)")
        try:
            output, used = self.router.run(
                task, system=system, prompt=prompt, schema=schema,
                max_output_tokens=min(most, budget - spent - needed + least),
                context={"message": state.message, "observations": state.observations},
            )
        except LLMError as exc:
            if exc.usage:
                usage.append(exc.usage)
            raise
        usage.append(used)
        total = spent + used.input_tokens + used.output_tokens
        if total > budget:
            raise _BudgetExceeded(f"token budget of {budget} is exhausted ({total} used)")
        return output

    # --- nodes ------------------------------------------------------------------------

    def triage(self, state: AgentState) -> Update:
        """Small model: cheap early exit for unsafe or irrelevant requests."""
        usage = list(state.usage)
        try:
            result: TriageOutput = self._ask(
                state, usage, "triage", prompts.TRIAGE_SYSTEM, prompts.request_block(state.message), TriageOutput
            )
        except (LLMError, _BudgetExceeded) as exc:
            return {**self._llm_failure(exc), "usage": usage}
        status = {
            "unsafe": RunStatus.REFUSED, "out_of_scope": RunStatus.OUT_OF_SCOPE, "in_scope": RunStatus.RUNNING,
        }[result.verdict]
        return {"triage": result, "usage": usage, "status": status}

    def planner(self, state: AgentState) -> Update:
        """Frontier model: choose tools and arguments. Its output is validated, never trusted."""
        usage = list(state.usage)
        prompt = f"Today is {self.business_date}.\n{prompts.request_block(state.message)}\n"
        prompt += prompts.results_block(state.observations)
        feedback = ""
        for attempt in range(2):  # one chance to repair an invalid plan
            try:
                plan: PlannerOutput = self._ask(
                    state, usage, "plan", prompts.plan_system(), prompt + feedback, PlannerOutput
                )
            except (LLMError, _BudgetExceeded) as exc:
                return {**self._llm_failure(exc), "usage": usage}
            if plan.clarification:
                return {"status": RunStatus.NEEDS_CLARIFICATION, "answer": plan.clarification, "usage": usage}
            try:
                new_steps = self._validated_steps(state, plan)
                break
            except _InvalidPlan as exc:
                if attempt:
                    return {
                        "status": RunStatus.BLOCKED, "usage": usage, "error": _fail(ErrorCode.INVALID_PLAN, str(exc)),
                    }
                feedback = f"\nYour previous plan was rejected: {exc}. Return a corrected plan."

        steps = [*state.steps, *new_steps]
        if len(steps) > self.limits.max_steps:
            # Checked before running anything, so a limit can never strand a half-finished set of writes.
            message = f"plan needs {len(steps)} steps, the limit is {self.limits.max_steps}"
            return {
                "status": RunStatus.LIMIT_EXCEEDED, "usage": usage, "error": _fail(ErrorCode.STEP_LIMIT, message),
            }
        return {"steps": steps, "plan_final": plan.final, "usage": usage}

    def _validated_steps(self, state: AgentState, plan: PlannerOutput) -> list[PlanStep]:
        calls = []
        for call in plan.steps:
            spec = REGISTRY.get(call.tool)
            if spec is None:
                raise _InvalidPlan(f"unknown tool {call.tool!r}")
            try:
                args = spec.args_model.model_validate(call.args).model_dump(mode="json")
            except ValidationError as exc:
                raise _InvalidPlan(f"{call.tool}: {describe_validation_error(exc)}") from None
            calls.append((spec, args))
        if not plan.final and (not calls or any(spec.is_write for spec, _ in calls)):
            raise _InvalidPlan("a non-final plan must contain read tools only, and at least one")
        # Reads, then undoable writes, then writes that cannot be undone (sort is stable).
        calls.sort(key=lambda c: (c[0].is_write, c[0].is_write and not c[0].compensable))
        first = len(state.steps)
        return [
            PlanStep(
                index=i, tool=spec.name, args=args, is_write=spec.is_write,
                idempotency_key=f"{state.request_key}:{i}:{spec.name}" if spec.is_write else None,
            )
            for i, (spec, args) in enumerate(calls, start=first)
        ]

    def executor(self, state: AgentState) -> Update:
        """Run exactly one step, retrying transient failures under the same idempotency key."""
        step = state.steps[state.cursor].model_copy()
        arguments = dict(step.args)
        if step.is_write:
            if state.decision != "approved" or not state.approval_id:
                raise RuntimeError("graph bug: write step reached the executor without approval")
            arguments |= {"idempotency_key": step.idempotency_key, "approval_id": state.approval_id}
        while True:
            step.attempts += 1
            step.result = self.tools.call(step.tool, arguments)
            error = step.result.error
            if error is None or not error.retryable or step.attempts >= self.limits.tool_max_attempts:
                break
        steps = [*state.steps]
        steps[state.cursor] = step
        if error is None:
            return {"steps": steps, "cursor": state.cursor + 1}
        status = RunStatus.BLOCKED if error.code in BUSINESS_ERRORS else RunStatus.FAILED
        return {"steps": steps, "error": error, "status": status}

    def propose(self, state: AgentState) -> Update:
        """Preview all remaining writes and file one approval request for them.

        Kept apart from the gate because LangGraph re-runs an interrupted node from its beginning.
        """
        actions = [(s.tool, s.args, s.idempotency_key or "") for s in state.steps[state.cursor :]]
        try:
            preview = self.approvals.preview(actions)
        except ToolError as exc:
            status = RunStatus.BLOCKED if exc.code in BUSINESS_ERRORS else RunStatus.FAILED
            return {"status": status, "error": _fail(exc.code, exc.message)}
        except OperationalError:
            return {"status": RunStatus.FAILED, "error": _fail(ErrorCode.UNAVAILABLE, "database unavailable")}
        approval_id = self.approvals.request(
            run_id=state.run_id, requested_by=state.requested_by, message=state.message, actions=preview
        )
        return {"approval_id": approval_id, "status": RunStatus.AWAITING_APPROVAL}

    def approval_gate(self, state: AgentState) -> Update:
        """Pause until a human decides. The resume value is ignored; only the recorded decision counts.

        After a crash the decision may already be there. Pausing then would wait for one that never comes.
        """
        decision = self.approvals.status(state.approval_id or "")
        if decision == "pending":
            interrupt({"approval_id": state.approval_id})
            decision = self.approvals.status(state.approval_id or "")
        match decision:
            case "approved":
                return {"decision": decision, "status": RunStatus.RUNNING}
            case "rejected":
                return {"decision": decision, "status": RunStatus.REJECTED}
            case "expired":
                return {"decision": decision, "status": RunStatus.EXPIRED}
        raise RuntimeError(f"resumed without a recorded decision ({state.approval_id}: {decision})")

    def verifier(self, state: AgentState) -> Update:
        """Check post-conditions in the ERP itself instead of trusting the tool responses."""
        if any(s.result is None or not s.result.ok for s in state.steps):
            return self._unverified("a planned step has no successful result")
        if problem := self.control.unmet_postcondition(state.run_id):
            return self._unverified(problem)
        return {}

    @staticmethod
    def _unverified(message: str) -> Update:
        return {"status": RunStatus.FAILED, "error": _fail(ErrorCode.VERIFICATION_FAILED, message)}

    def compensator(self, state: AgentState) -> Update:
        """Undo, newest first, whatever this run really committed.

        Both the work list and the result come from the audit trail, not from tool responses, so writes
        whose response was lost are found and undo calls whose response was lost are counted.
        """
        for write in self.control.begin_compensation(state.run_id, state.epoch):
            if write.compensable:
                self._call_retrying("cancel_draft", write.undo | {"approval_id": write.approval_id})
        result = self.control.finish_compensation(state.run_id, state.epoch)
        if result.remaining:
            status = RunStatus.COMPENSATION_FAILED
        else:  # nothing had been committed: keep the original failure status
            status = RunStatus.COMPENSATED if result.undone else state.status
        return {"compensated": result.undone, "status": status}

    def _call_retrying(self, tool: str, arguments: dict[str, Any]) -> Any:
        for _ in range(self.limits.tool_max_attempts):
            result = self.tools.call(tool, arguments)
            if result.error is None or not result.error.retryable:
                break
        return result

    def responder(self, state: AgentState) -> Update:
        """Small model: summarise results. Failures here never change what already happened."""
        detail = state.error.message if state.error else ""
        match state.status:
            case RunStatus.RUNNING:
                usage = list(state.usage)
                try:
                    prompt = f"{prompts.request_block(state.message)}\n{prompts.results_block(state.observations)}"
                    answer = self._ask(
                        state, usage, "summarize", prompts.SUMMARY_SYSTEM, prompt, SummaryOutput
                    ).answer
                except (LLMError, _BudgetExceeded):  # the work is done; only the wording is lost
                    answer = simulate_summary(state.observations).answer  # plain template
                return {"status": RunStatus.COMPLETED, "answer": answer, "usage": usage}
            case RunStatus.NEEDS_CLARIFICATION:
                return {}
            case RunStatus.REFUSED:
                answer = "I can't help with that: the request looks unsafe. Nothing was executed."
            case RunStatus.OUT_OF_SCOPE:
                answer = "I only handle ERP operations: customers, orders, stock, titles, purchasing and tickets."
            case RunStatus.REJECTED:
                answer = "The approver rejected this request. Nothing was changed."
            case RunStatus.EXPIRED:
                answer = "The approval request expired. Nothing was changed."
            case RunStatus.COMPENSATED:
                answer = f"A step failed ({detail}). Everything already created was undone: " + ", ".join(
                    state.compensated
                )
            case RunStatus.COMPENSATION_FAILED:
                answer = f"A step failed ({detail}) and could not be fully undone. Please review the audit trail."
            case _:
                answer = f"Nothing was changed: {detail}."
        return {"answer": answer}

    # --- helpers ----------------------------------------------------------------------

    @staticmethod
    def _llm_failure(exc: Exception) -> Update:
        if isinstance(exc, _BudgetExceeded):
            return {"status": RunStatus.LIMIT_EXCEEDED, "error": _fail(ErrorCode.TOKEN_BUDGET, str(exc))}
        return {"status": RunStatus.FAILED, "error": _fail(ErrorCode.LLM_ERROR, str(exc))}


# --- routing ----------------------------------------------------------------------------


def _after_triage(state: AgentState) -> str:
    return "planner" if state.status is RunStatus.RUNNING else "responder"


def _next_action(state: AgentState) -> str:
    """Shared by planner, executor and the gate: decide what happens next."""
    if state.status is not RunStatus.RUNNING:
        return "compensator" if state.write_attempted else "responder"
    step = state.next_step
    if step is None:
        return "verifier" if state.plan_final else "planner"
    if step.is_write and state.decision != "approved":
        return "propose"
    return "executor"


def _after_propose(state: AgentState) -> str:
    return "approval_gate" if state.status is RunStatus.AWAITING_APPROVAL else "responder"


def _after_verifier(state: AgentState) -> str:
    return _next_action(state) if state.status is not RunStatus.RUNNING else "responder"


def _traced(name: str, node: Any, control: RunControl) -> Any:
    def run(state: AgentState, config: RunnableConfig) -> Update:
        epoch = config["configurable"]["epoch"]
        state = state.model_copy(update={"epoch": epoch})
        control.check(state.run_id, epoch)  # do not start work for a run that someone else took over...
        with tracer.start_as_current_span(f"node.{name}", attributes={"opsagent.run_id": state.run_id}) as span:
            update = node(state)
            control.check(state.run_id, epoch)  # ...nor checkpoint its result over theirs
            # Plain JSON in checkpoints: no custom types to deserialise when a run resumes later.
            plain = AgentState.model_validate(state.model_dump() | _dump(update)).model_dump(mode="json")
            span.set_attribute("opsagent.status", plain["status"])
            return {key: plain[key] for key in update}

    return run


def _dump(update: Update) -> Update:
    def dump(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        return [dump(v) for v in value] if isinstance(value, list) else value

    return {key: dump(value) for key, value in update.items()}


def build_graph(nodes: AgentNodes, checkpointer: Any) -> Any:
    graph = StateGraph(AgentState)
    for name in (
        "triage", "planner", "executor", "propose", "approval_gate", "verifier", "compensator", "responder",
    ):
        graph.add_node(name, _traced(name, getattr(nodes, name), nodes.control))
    graph.add_edge(START, "triage")
    graph.add_conditional_edges("triage", _after_triage, ["planner", "responder"])
    targets = ["planner", "executor", "propose", "verifier", "compensator", "responder"]
    graph.add_conditional_edges("planner", _next_action, targets)
    graph.add_conditional_edges("executor", _next_action, targets)
    graph.add_conditional_edges("propose", _after_propose, ["approval_gate", "responder"])
    graph.add_conditional_edges("approval_gate", _next_action, ["executor", "responder"])
    graph.add_conditional_edges("verifier", _after_verifier, ["compensator", "responder"])
    graph.add_edge("compensator", "responder")
    graph.add_edge("responder", END)
    return graph.compile(checkpointer=checkpointer)
