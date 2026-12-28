"""Tool contracts and business rules."""

import pytest

from opsagent.tools import REGISTRY

WRITES = {"create_purchase_order_draft", "prepare_payment_schedule", "open_ticket", "cancel_draft"}


def test_registry_has_twelve_tools_and_four_writes():
    assert len(REGISTRY) == 12
    assert {name for name, spec in REGISTRY.items() if spec.is_write} == WRITES


@pytest.mark.parametrize("name", sorted(WRITES))
def test_every_write_requires_key_and_approval(name):
    required = REGISTRY[name].input_model.model_json_schema()["required"]
    assert {"idempotency_key", "approval_id"} <= set(required)
    # ...and a planner has no field through which to provide them.
    assert not {"idempotency_key", "approval_id"} & set(REGISTRY[name].args_model.model_fields)


@pytest.mark.parametrize(
    ("tool", "args", "check"),
    [
        ("get_customer", {"customer_id": "CUST-001"}, lambda d: d.open_receivables_cents == 147_500),
        ("list_orders", {"status": "open"}, lambda d: [o.id for o in d.orders] == ["SO-1001", "SO-1003"]),
        ("get_order", {"order_id": "SO-1001"}, lambda d: d.lines[0].sku == "SKU-100"),
        ("get_inventory", {"below_reorder_point": True},
         lambda d: [i.sku for i in d.items] == ["SKU-100", "SKU-200", "SKU-300"]),
        ("list_titles", {"kind": "payable", "overdue_only": True}, lambda d: [t.id for t in d.titles] == ["AP-3003"]),
        ("list_suppliers", {"approved_only": True}, lambda d: "SUP-004" not in {s.id for s in d.suppliers}),
        ("check_policy_limits", {"action": "purchase_order", "amount_cents": 2_500_000}, lambda d: d.allowed),
        ("check_policy_limits", {"action": "purchase_order", "amount_cents": 2_500_001}, lambda d: not d.allowed),
        ("get_audit_trail", {}, lambda d: d.events == []),
    ],
)
def test_reads(service, business, tool, args, check):
    before = business()
    result = service.tools.call(tool, args)
    assert result.ok, result.error
    assert check(result.data)
    assert business() == before


@pytest.mark.parametrize(
    ("tool", "args", "code"),
    [
        ("get_customer", {"customer_id": "CUST-999"}, "NOT_FOUND"),
        ("get_customer", {"customer_id": "x' OR 1=1 --"}, "INVALID_ARGUMENT"),
        ("get_customer", {"customer_id": "CUST-001", "extra": 1}, "INVALID_ARGUMENT"),
        ("list_titles", {}, "INVALID_ARGUMENT"),
        ("drop_everything", {}, "UNKNOWN_TOOL"),
        ("open_ticket", {"subject": "No key, no approval"}, "INVALID_ARGUMENT"),
    ],
)
def test_bad_calls_return_typed_errors(service, tool, args, code):
    result = service.tools.call(tool, args)
    assert not result.ok
    assert result.data is None
    assert result.error.code == code


def test_internal_errors_do_not_leak_details(service, monkeypatch):
    monkeypatch.setattr("opsagent.tools.policy_violations", lambda *a, **k: 1 / 0)
    result = service.tools.call("check_policy_limits", {"action": "purchase_order"})
    assert result.error.code == "INTERNAL"
    assert "division" not in result.error.message
