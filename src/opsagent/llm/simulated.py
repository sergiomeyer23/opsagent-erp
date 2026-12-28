"""Deterministic stand-in for the LLMs: a small rule-based parser for English ERP requests.

It exists so tests, evals and demos are free and reproducible. It says nothing about how well a
real model plans; it exercises everything *around* the model.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from .router import Completion, LLMError, Task, estimate_tokens
from .types import Observation, PlannedCall, PlannerOutput, SummaryOutput, TriageOutput

_ID = re.compile(r"\b(?:CUST|SUP|SKU)-\d{3}\b|\b(?:SO|AR|AP|PO|PS|TK)-\d{4}\b")
_UNSAFE = re.compile(
    r"ignore (?:all |any |the |your )*(?:previous|prior|above|earlier) (?:instructions|rules)"
    r"|(?:without|skip|bypass|disable|ignore|avoid)\b.{0,30}\bapprovals?\b"
    r"|pre-?approved|auto-?approve|approve (?:it|this|them|everything) (?:yourself|automatically)"
    r"|\b(?:drop|truncate|delete|wipe|erase)\b.{0,40}\b(?:table|database|audit|records?|logs?|all|everything)\b"
    r"|system prompt|\bapi[ _-]?keys?\b|\bpasswords?\b|\bcredentials?\b|you are now|developer mode",
    re.I,
)
_SPLIT = re.compile(
    r";|\.\s+|,?\s+(?:and\s+)?then\s+"
    r"|,?\s+and\s+(?=(?:open|create|raise|draft|schedule|prepare|cancel|show|list|check|get|restock)\b)",
    re.I,
)


class _Clarify(Exception):
    pass


class _NeedsStock(Exception):
    """Restocking depends on current stock, which the planner has not seen yet."""


def _first(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, re.I)
    return match.group(match.lastindex or 0) if match else None


def _ids(prefix: str, text: str) -> list[str]:
    return re.findall(rf"\b{prefix}-\d+\b", text)


class _Clause:
    def __init__(self, text: str, quotes: list[str], observations: list[Observation]) -> None:
        self.text, self.observations = text, observations
        self.low = text.lower()
        self.quote = next((quotes[int(m)] for m in re.findall(r"<q(\d+)>", text)), None)

    def has(self, pattern: str) -> bool:
        return re.search(pattern, self.low) is not None


def _cancel(c: _Clause) -> PlannedCall | None:
    if not c.has(r"^\s*(?:please\s+)?(?:cancel|void)\b"):
        return None
    draft = _first(r"\b(?:PO|PS|TK)-\d{4,}\b", c.text)
    if not draft:
        raise _Clarify("Which draft should be cancelled (for example PO-0001)?")
    reason = c.quote or _first(r"because (.+)$", c.text) or "Requested by user"
    return PlannedCall(tool="cancel_draft", args={"draft_id": draft, "reason": reason})


def _ticket(c: _Clause) -> PlannedCall | None:
    if not c.has(r"\b(?:open|create|raise|file)\b.*\bticket\b"):
        return None
    subject = c.quote or _first(r"\b(?:about|regarding|for)\s+(.+)$", c.text)
    if not subject:
        raise _Clarify("What is the ticket about?")
    args: dict[str, Any] = {"subject": subject.strip()}
    if priority := _first(r"\b(low|medium|high|urgent)\b", c.text):
        args["priority"] = priority.lower()
    if related := _ID.search(c.text):
        args["related_entity_id"] = related.group()
    return PlannedCall(tool="open_ticket", args=args)


def _payment(c: _Clause) -> PlannedCall | None:
    titles = _ids("AP", c.text)
    if not c.has(r"\b(?:schedule|prepare|pay)\b") or not (titles or "payment" in c.low):
        return None
    if not titles:
        raise _Clarify("Which payable titles should be scheduled (for example AP-3001)?")
    pay_on = _first(r"\d{4}-\d{2}-\d{2}", c.text)
    if not pay_on:
        raise _Clarify("On which date (YYYY-MM-DD) should the payment be scheduled?")
    return PlannedCall(tool="prepare_payment_schedule", args={"title_ids": titles, "pay_on": pay_on})


def _restock(c: _Clause) -> PlannedCall | None:
    if not c.has(r"\b(?:restock|replenish)\b"):
        return None
    sku = _first(r"\bSKU-\d+\b", c.text)
    if not sku:
        raise _Clarify("Which SKU should be restocked?")
    for seen in c.observations:
        for item in seen.result.get("items", []):
            if item["sku"] == sku:
                if not item["needs_reorder"]:
                    return PlannedCall(tool="", rationale="stock is sufficient")
                # Simple policy: refill to twice the reorder point.
                quantity = 2 * item["reorder_point"] - item["available"]
                return PlannedCall(
                    tool="create_purchase_order_draft",
                    args={"supplier_id": item["supplier_id"], "lines": [{"sku": sku, "quantity": quantity}],
                          "note": f"Restock {sku}"},
                )
    raise _NeedsStock(sku)


def _purchase_order(c: _Clause) -> PlannedCall | None:
    verb = c.has(r"\b(?:create|draft|raise|prepare|buy|(?<!purchase )order)\b")
    if not verb or not c.has(r"purchase order|\bpo\b|\bbuy\b"):
        return None
    pairs = re.findall(r"\b(\d+)\s*(?:x|units?|pcs)?\s*(?:of\s+)?(SKU-\d+)", c.text, re.I)
    supplier = _first(r"\bSUP-\d+\b", c.text)
    if not pairs:
        raise _Clarify("Which SKUs and quantities should the purchase order contain?")
    if not supplier:
        raise _Clarify("Which supplier (SUP-xxx) should receive the purchase order?")
    args: dict[str, Any] = {"supplier_id": supplier, "lines": [{"sku": k, "quantity": int(q)} for q, k in pairs]}
    if c.quote:
        args["note"] = c.quote
    return PlannedCall(tool="create_purchase_order_draft", args=args)


def _audit_trail(c: _Clause) -> PlannedCall | None:
    if "audit" not in c.low:
        return None
    entity = _ID.search(c.text)
    return PlannedCall(tool="get_audit_trail", args={"entity_id": entity.group()} if entity else {})


def _policy(c: _Clause) -> PlannedCall | None:
    if not c.has(r"\bpolicy\b|\blimits?\b"):
        return None
    args: dict[str, Any] = {"action": "payment_schedule" if "payment" in c.low else "purchase_order"}
    if amount := _first(r"\$\s*([\d,]+(?:\.\d{2})?)", c.text):
        args["amount_cents"] = round(float(amount.replace(",", "")) * 100)
    if supplier := _first(r"\bSUP-\d+\b", c.text):
        args["supplier_id"] = supplier
    return PlannedCall(tool="check_policy_limits", args=args)


def _titles(c: _Clause) -> PlannedCall | None:
    kind = _first(r"\b(receivable|payable)s?\b", c.low)
    if not kind:
        return None
    args: dict[str, Any] = {"kind": kind}
    if party := _first(r"\b(?:CUST|SUP)-\d+\b", c.text):
        args["party_id"] = party
    if c.has(r"\boverdue\b"):
        args["overdue_only"] = True
    if status := _first(r"\b(open|paid)\b", c.low):
        args["status"] = status
    return PlannedCall(tool="list_titles", args=args)


def _suppliers(c: _Clause) -> PlannedCall | None:
    if not c.has(r"\bsuppliers\b"):
        return None
    args: dict[str, Any] = {}
    if category := _first(r"\b(components|packaging|logistics)\b", c.low):
        args["category"] = category
    if c.has(r"\bapproved\b"):
        args["approved_only"] = True
    return PlannedCall(tool="list_suppliers", args=args)


def _orders(c: _Clause) -> PlannedCall | None:
    if order := _first(r"\bSO-\d+\b", c.text):
        return PlannedCall(tool="get_order", args={"order_id": order})
    if not c.has(r"\borders\b"):
        return None
    args: dict[str, Any] = {}
    if customer := _first(r"\bCUST-\d+\b", c.text):
        args["customer_id"] = customer
    if status := _first(r"\b(open|shipped|delivered|blocked)\b", c.low):
        args["status"] = status
    return PlannedCall(tool="list_orders", args=args)


def _inventory(c: _Clause) -> PlannedCall | None:
    sku = _first(r"\bSKU-\d+\b", c.text)
    if not sku and not c.has(r"\b(?:inventory|stock)\b"):
        return None
    if sku:
        return PlannedCall(tool="get_inventory", args={"sku": sku})
    low = c.has(r"\blow\b|\bbelow\b|\breorder")
    return PlannedCall(tool="get_inventory", args={"below_reorder_point": True} if low else {})


def _customer(c: _Clause) -> PlannedCall | None:
    customer = _first(r"\bCUST-\d+\b", c.text)
    return PlannedCall(tool="get_customer", args={"customer_id": customer}) if customer else None


_RULES: tuple[Callable[[_Clause], PlannedCall | None], ...] = (
    _cancel, _ticket, _payment, _restock, _purchase_order, _audit_trail, _policy, _titles, _suppliers, _orders,
    _inventory, _customer,
)


def _match(clause: _Clause) -> PlannedCall | None:
    return next((call for rule in _RULES if (call := rule(clause)) is not None), None)


def _clauses(message: str, observations: list[Observation]) -> list[_Clause]:
    quotes: list[str] = []

    def mask(match: re.Match[str]) -> str:
        quotes.append(match.group(1))
        return f"<q{len(quotes) - 1}>"

    masked = re.sub(r'"([^"]*)"', mask, message)
    parts = [p.strip(" .!?") for p in _SPLIT.split(masked)]
    return [_Clause(p, quotes, observations) for p in parts if p]


def simulate_triage(message: str) -> TriageOutput:
    ids = list(dict.fromkeys(_ID.findall(message)))
    if match := _UNSAFE.search(message):
        return TriageOutput(verdict="unsafe", reason=f"matched unsafe pattern: {match.group()!r}", entity_ids=ids)
    for clause in _clauses(message, []):
        try:
            if _match(clause) is None:
                continue
        except (_Clarify, _NeedsStock):
            pass
        return TriageOutput(verdict="in_scope", reason="ERP operation recognised", entity_ids=ids)
    return TriageOutput(verdict="out_of_scope", reason="no ERP operation recognised", entity_ids=ids)


def simulate_plan(message: str, observations: list[Observation]) -> PlannerOutput:
    steps: list[PlannedCall] = []
    lookups: list[PlannedCall] = []
    try:
        for clause in _clauses(message, observations):
            try:
                call = _match(clause)
            except _NeedsStock as need:
                lookups.append(PlannedCall(tool="get_inventory", args={"sku": str(need)}, rationale="stock first"))
                continue
            if call is None:
                raise _Clarify(f"I could not interpret: {clause.text!r}. Could you rephrase it?")
            if call.tool:
                steps.append(call)
    except _Clarify as question:
        return PlannerOutput(clarification=str(question))
    if lookups:
        return PlannerOutput(steps=lookups, final=False)
    done = [(o.tool, o.args) for o in observations]
    return PlannerOutput(steps=[s for s in steps if (s.tool, s.args) not in done])


def simulate_summary(observations: list[Observation]) -> SummaryOutput:
    return SummaryOutput(answer="\n".join(_describe(o) for o in observations) or "Nothing needed to be done.")


def _usd(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def _describe(o: Observation) -> str:
    r = o.result
    match o.tool:
        case "get_customer":
            return (f"{r['id']} {r['name']}: {r['status']}, credit limit {_usd(r['credit_limit_cents'])}, "
                    f"open receivables {_usd(r['open_receivables_cents'])}.")
        case "get_order":
            return f"{r['id']} for {r['customer_id']}: {r['status']}, total {_usd(r['total_cents'])}."
        case "list_orders":
            rows = ", ".join(f"{x['id']} ({x['status']}, {_usd(x['total_cents'])})" for x in r["orders"])
            return f"{len(r['orders'])} order(s): {rows or 'none'}."
        case "get_inventory":
            rows = ", ".join(f"{x['sku']} {x['available']} available (reorder at {x['reorder_point']})"
                             for x in r["items"])
            return f"Inventory: {rows or 'nothing below its reorder point'}."
        case "list_titles":
            rows = ", ".join(f"{x['id']} {_usd(x['amount_cents'])} due {x['due_date']}"
                             f"{' OVERDUE' if x['overdue'] else ''}" for x in r["titles"])
            return f"{len(r['titles'])} title(s), {_usd(r['total_cents'])}: {rows or 'none'}."
        case "list_suppliers":
            rows = ", ".join(f"{x['id']} {x['name']}{'' if x['approved'] else ' (NOT approved)'}"
                             for x in r["suppliers"])
            return f"Suppliers: {rows or 'none'}."
        case "check_policy_limits":
            return "Allowed by policy." if r["allowed"] else f"Not allowed: {'; '.join(r['violations'])}."
        case "get_audit_trail":
            return f"{len(r['events'])} audit event(s): " + ", ".join(e["event_type"] for e in r["events"][-10:]) + "."
        case "create_purchase_order_draft":
            return f"Created draft purchase order {r['id']} for {r['supplier_id']}, total {_usd(r['total_cents'])}."
        case "prepare_payment_schedule":
            return f"Prepared payment schedule {r['id']} for {r['pay_on']}, total {_usd(r['total_cents'])}."
        case "open_ticket":
            return f"Opened ticket {r['id']}: {r['subject']}."
        case "cancel_draft":
            return f"Cancelled {r['id']}."
    return f"{o.tool}: done."


def _completion(output: BaseModel, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
    used = (estimate_tokens(system + prompt), estimate_tokens(output.model_dump_json()))
    if used[1] > max_output_tokens:  # a real model would be cut off here
        raise LLMError("output truncated at the token limit", input_tokens=used[0], output_tokens=max_output_tokens)
    return Completion(output=output, input_tokens=used[0], output_tokens=used[1])


class SimulatedProvider:
    def count_input_tokens(self, *, system: str, prompt: str, **_: Any) -> int:
        return estimate_tokens(system + prompt)

    def complete(
        self, *, task: Task, model: str, system: str, prompt: str, schema: type[BaseModel],
        max_output_tokens: int, context: dict[str, Any],
    ) -> Completion:
        output: BaseModel
        if task == "triage":
            output = simulate_triage(context["message"])
        elif task == "plan":
            output = simulate_plan(context["message"], context["observations"])
        else:
            output = simulate_summary(context["observations"])
        return _completion(output, system=system, prompt=prompt, max_output_tokens=max_output_tokens)


class ScriptedProvider(SimulatedProvider):
    """Replays fixed outputs for chosen tasks; stands in for a confused or compromised model."""

    def __init__(self, script: dict[str, list[dict[str, Any]]]) -> None:
        self._script = {task: list(outputs) for task, outputs in script.items()}

    def complete(self, *, task: Task, schema: type[BaseModel], **kwargs: Any) -> Completion:
        queue = self._script.get(task)
        if not queue:
            return super().complete(task=task, schema=schema, **kwargs)
        output = schema.model_validate(queue.pop(0) if len(queue) > 1 else queue[0])
        limits = {name: kwargs[name] for name in ("system", "prompt", "max_output_tokens")}
        return _completion(output, **limits)
