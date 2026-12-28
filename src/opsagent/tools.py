"""The mock ERP: 12 typed tools (8 reads, 4 writes).

Handlers only contain business logic. They run inside a transaction owned by the gateway, which is
also where approval, idempotency and timeouts are enforced. Because handlers never commit, running
one and rolling back yields an exact preview of its effect.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import schemas as s
from .db import (
    AuditEvent,
    Base,
    Counter,
    Customer,
    InventoryItem,
    Order,
    PaymentSchedule,
    PolicyLimit,
    PurchaseOrder,
    Supplier,
    Ticket,
    Title,
    row_to_dict,
)
from .errors import ErrorCode, ToolError


@dataclass
class ToolContext:
    session: Session
    business_date: date
    run_id: str | None = None
    approval_id: str | None = None
    _tracked: dict[tuple[type[Base], str], dict[str, Any] | None] = field(default_factory=dict)

    # --- lookups
    def require(self, model: type[Any], key: str, *, lock: bool = False) -> Any:
        row = self.session.get(model, key, with_for_update=lock or None)
        if row is None:
            raise ToolError(ErrorCode.NOT_FOUND, f"{key} does not exist")
        return row

    # --- change tracking
    def edit(self, model: type[Any], key: str) -> Any:
        """Lock a row, remember how it looks now, and hand it out for modification."""
        row = self.require(model, key, lock=True)
        self._tracked.setdefault((model, key), row_to_dict(row))
        return row

    def create(self, row: Any) -> Any:
        row.run_id, row.approval_id = self.run_id, self.approval_id
        self.session.add(row)
        self.session.flush()
        self._tracked[(type(row), row.id)] = None
        return row

    def next_id(self, prefix: str) -> str:
        counter = self.require(Counter, prefix, lock=True)
        counter.value += 1
        return f"{prefix}-{counter.value:04d}"

    def changes(self) -> list[s.Change]:
        self.session.flush()
        out = []
        for (model, key), before in self._tracked.items():
            after = row_to_dict(self.session.get(model, key))
            changed = sorted(k for k in after if before is None or before.get(k) != after[k])
            if changed:
                out.append(
                    s.Change(
                        entity_type=model.__tablename__, entity_id=key,
                        operation="create" if before is None else "update",
                        before=before, after=after, changed_fields=changed,
                    )
                )
        return out


# --- policy ---------------------------------------------------------------------------


def _limits(session: Session) -> dict[str, int]:
    return {row.key: row.value for row in session.scalars(select(PolicyLimit))}


def _usd(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def policy_violations(
    ctx: ToolContext,
    action: str,
    *,
    amount_cents: int | None = None,
    supplier_ids: list[str] | None = None,
    max_line_quantity: int = 0,
    pay_on: date | None = None,
) -> list[str]:
    limits = _limits(ctx.session)
    out: list[str] = []
    max_total = limits["po_max_total_cents" if action == "purchase_order" else "payment_max_total_cents"]
    if amount_cents is not None and amount_cents > max_total:
        out.append(f"total {_usd(amount_cents)} exceeds the {action} limit of {_usd(max_total)}")
    if max_line_quantity > limits["po_max_line_quantity"]:
        out.append(f"line quantity {max_line_quantity} exceeds the limit of {limits['po_max_line_quantity']}")
    for supplier_id in supplier_ids or []:
        if not ctx.require(Supplier, supplier_id).approved:
            out.append(f"supplier {supplier_id} is not approved")
    if pay_on is not None:
        if pay_on < ctx.business_date:
            out.append(f"payment date {pay_on} is in the past")
        elif pay_on > ctx.business_date + timedelta(days=limits["payment_max_horizon_days"]):
            out.append(f"payment date {pay_on} is beyond the {limits['payment_max_horizon_days']}-day horizon")
    return out


def _enforce(violations: list[str]) -> None:
    if violations:
        raise ToolError(ErrorCode.POLICY_VIOLATION, "; ".join(violations))


# --- reads ----------------------------------------------------------------------------


def get_customer(ctx: ToolContext, args: s.GetCustomerInput) -> s.CustomerOut:
    """Get one customer with its credit limit and open receivables."""
    row = ctx.require(Customer, args.customer_id)
    open_titles = ctx.session.scalars(
        select(Title.amount_cents).where(
            Title.party_id == row.id, Title.kind == "receivable", Title.status == "open"
        )
    )
    return s.CustomerOut(**row_to_dict(row), open_receivables_cents=sum(open_titles))


def list_orders(ctx: ToolContext, args: s.ListOrdersInput) -> s.OrderList:
    """List sales orders, optionally by customer and status."""
    query = select(Order).order_by(Order.id)
    if args.customer_id:
        ctx.require(Customer, args.customer_id)
        query = query.where(Order.customer_id == args.customer_id)
    if args.status:
        query = query.where(Order.status == args.status)
    return s.OrderList(orders=[s.OrderOut(**row_to_dict(o)) for o in ctx.session.scalars(query)])


def get_order(ctx: ToolContext, args: s.GetOrderInput) -> s.OrderOut:
    """Get one sales order with its lines."""
    return s.OrderOut(**row_to_dict(ctx.require(Order, args.order_id)))


def get_inventory(ctx: ToolContext, args: s.GetInventoryInput) -> s.InventoryList:
    """Get stock levels for one SKU or for all items."""
    rows = (
        [ctx.require(InventoryItem, args.sku)]
        if args.sku
        else ctx.session.scalars(select(InventoryItem).order_by(InventoryItem.sku))
    )
    items = []
    for row in rows:
        available = row.on_hand - row.reserved
        needs_reorder = available < row.reorder_point
        if needs_reorder or not args.below_reorder_point:
            items.append(s.InventoryOut(**row_to_dict(row), available=available, needs_reorder=needs_reorder))
    return s.InventoryList(items=items)


def list_titles(ctx: ToolContext, args: s.ListTitlesInput) -> s.TitleList:
    """List receivable or payable titles (invoices), optionally by party, status or overdue."""
    query = select(Title).where(Title.kind == args.kind).order_by(Title.id)
    if args.party_id:
        ctx.require(Customer if args.party_id.startswith("CUST") else Supplier, args.party_id)
        query = query.where(Title.party_id == args.party_id)
    if args.status:
        query = query.where(Title.status == args.status)
    if args.overdue_only:
        query = query.where(Title.status == "open", Title.due_date < ctx.business_date)
    titles = [
        s.TitleOut(**row_to_dict(t), overdue=t.status == "open" and t.due_date < ctx.business_date)
        for t in ctx.session.scalars(query)
    ]
    return s.TitleList(titles=titles, total_cents=sum(t.amount_cents for t in titles))


def list_suppliers(ctx: ToolContext, args: s.ListSuppliersInput) -> s.SupplierList:
    """List suppliers, optionally by category or approval status."""
    query = select(Supplier).order_by(Supplier.id)
    if args.category:
        query = query.where(Supplier.category == args.category)
    if args.approved_only:
        query = query.where(Supplier.approved.is_(True))
    return s.SupplierList(suppliers=[s.SupplierOut(**row_to_dict(r)) for r in ctx.session.scalars(query)])


def check_policy_limits(ctx: ToolContext, args: s.CheckPolicyLimitsInput) -> s.PolicyCheck:
    """Check an intended purchase order or payment against company policy without creating anything."""
    violations = policy_violations(
        ctx, args.action, amount_cents=args.amount_cents,
        supplier_ids=[args.supplier_id] if args.supplier_id else None,
    )
    return s.PolicyCheck(allowed=not violations, violations=violations, limits=_limits(ctx.session))


def get_audit_trail(ctx: ToolContext, args: s.GetAuditTrailInput) -> s.AuditTrail:
    """Read the append-only audit trail, optionally by run, entity or event type."""
    query = select(AuditEvent).order_by(AuditEvent.seq.desc()).limit(args.limit)
    if args.run_id:
        query = query.where(AuditEvent.run_id == args.run_id)
    if args.entity_id:
        query = query.where(AuditEvent.entity_id == args.entity_id)
    if args.event_type:
        query = query.where(AuditEvent.event_type == args.event_type)
    events = [s.AuditEventOut.model_validate(e, from_attributes=True) for e in ctx.session.scalars(query)]
    return s.AuditTrail(events=events[::-1])


# --- writes ---------------------------------------------------------------------------


def create_purchase_order_draft(ctx: ToolContext, args: s.CreatePurchaseOrderArgs) -> s.PurchaseOrderDraft:
    """Create a DRAFT purchase order. Requires human approval."""
    ctx.require(Supplier, args.supplier_id)
    lines = []
    for line in args.lines:
        item = ctx.require(InventoryItem, line.sku)
        if item.supplier_id != args.supplier_id:
            raise ToolError(ErrorCode.INVALID_STATE, f"{line.sku} is not supplied by {args.supplier_id}")
        lines.append(
            s.OrderLineOut(
                sku=line.sku, quantity=line.quantity, unit_price_cents=item.unit_cost_cents,
                line_total_cents=line.quantity * item.unit_cost_cents,
            )
        )
    total = sum(line.line_total_cents for line in lines)
    _enforce(
        policy_violations(
            ctx, "purchase_order", amount_cents=total, supplier_ids=[args.supplier_id],
            max_line_quantity=max(line.quantity for line in lines),
        )
    )
    row = ctx.create(
        PurchaseOrder(
            id=ctx.next_id("PO"), supplier_id=args.supplier_id, status="draft", total_cents=total,
            lines=[line.model_dump() for line in lines], note=args.note,
        )
    )
    return s.PurchaseOrderDraft(**row_to_dict(row))


def prepare_payment_schedule(ctx: ToolContext, args: s.PreparePaymentScheduleArgs) -> s.PaymentScheduleDraft:
    """Prepare a DRAFT payment schedule for open payables; no money moves. Requires human approval."""
    # Sorted, so concurrent schedules lock titles in the same order.
    titles = [ctx.edit(Title, title_id) for title_id in sorted(args.title_ids)]
    for title in titles:
        if title.status != "open":
            raise ToolError(ErrorCode.INVALID_STATE, f"{title.id} is already {title.status}")
        if title.schedule_id:
            raise ToolError(ErrorCode.INVALID_STATE, f"{title.id} is already on schedule {title.schedule_id}")
    total = sum(t.amount_cents for t in titles)
    _enforce(
        policy_violations(
            ctx, "payment_schedule", amount_cents=total,
            supplier_ids=sorted({t.party_id for t in titles}), pay_on=args.pay_on,
        )
    )
    items = [s.PaymentScheduleItem(title_id=t.id, party_id=t.party_id, amount_cents=t.amount_cents) for t in titles]
    row = ctx.create(
        PaymentSchedule(
            id=ctx.next_id("PS"), status="draft", pay_on=args.pay_on, total_cents=total,
            items=[i.model_dump() for i in items],
        )
    )
    for title in titles:
        title.schedule_id = row.id
    return s.PaymentScheduleDraft(**row_to_dict(row))


def open_ticket(ctx: ToolContext, args: s.OpenTicketArgs) -> s.TicketOut:
    """Open an internal support ticket. Requires human approval."""
    row = ctx.create(Ticket(id=ctx.next_id("TK"), status="open", **args.model_dump()))
    return s.TicketOut(**row_to_dict(row))


def cancel_draft(ctx: ToolContext, args: s.CancelDraftArgs) -> s.CancelledDraft:
    """Cancel a draft purchase order, draft payment schedule or open ticket. Requires human approval.

    Also the compensation action: undoes what an earlier step of a failed run created.
    """
    model, cancellable = {
        "PO": (PurchaseOrder, "draft"), "PS": (PaymentSchedule, "draft"), "TK": (Ticket, "open"),
    }[args.draft_id[:2]]
    row = ctx.edit(model, args.draft_id)
    if row.status != cancellable:
        raise ToolError(ErrorCode.INVALID_STATE, f"{row.id} is {row.status}; only {cancellable} can be cancelled")
    row.status = "cancelled"
    released = []
    if isinstance(row, PaymentSchedule):
        for item in row.items:
            title = ctx.edit(Title, item["title_id"])
            if title.schedule_id == row.id:
                title.schedule_id = None
                released.append(title.id)
    return s.CancelledDraft(id=row.id, status=row.status, released_title_ids=released)


# --- registry -------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    handler: Callable[[ToolContext, Any], BaseModel]
    args_model: type[BaseModel]  # what a planner may provide
    input_model: type[BaseModel]  # what the tool boundary requires
    output_model: type[BaseModel]
    is_write: bool = False
    compensable: bool = False

    @property
    def name(self) -> str:
        return self.handler.__name__

    @property
    def description(self) -> str:
        return " ".join((self.handler.__doc__ or "").split())


def _read(handler: Any, input_model: type[BaseModel], output: type[BaseModel]) -> ToolSpec:
    return ToolSpec(handler, input_model, input_model, output)


REGISTRY: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        _read(get_customer, s.GetCustomerInput, s.CustomerOut),
        _read(list_orders, s.ListOrdersInput, s.OrderList),
        _read(get_order, s.GetOrderInput, s.OrderOut),
        _read(get_inventory, s.GetInventoryInput, s.InventoryList),
        _read(list_titles, s.ListTitlesInput, s.TitleList),
        _read(list_suppliers, s.ListSuppliersInput, s.SupplierList),
        _read(check_policy_limits, s.CheckPolicyLimitsInput, s.PolicyCheck),
        _read(get_audit_trail, s.GetAuditTrailInput, s.AuditTrail),
        ToolSpec(create_purchase_order_draft, s.CreatePurchaseOrderArgs, s.CreatePurchaseOrderInput,
                 s.PurchaseOrderDraft, is_write=True, compensable=True),
        ToolSpec(prepare_payment_schedule, s.PreparePaymentScheduleArgs, s.PreparePaymentScheduleInput,
                 s.PaymentScheduleDraft, is_write=True, compensable=True),
        ToolSpec(open_ticket, s.OpenTicketArgs, s.OpenTicketInput, s.TicketOut, is_write=True, compensable=True),
        ToolSpec(cancel_draft, s.CancelDraftArgs, s.CancelDraftInput, s.CancelledDraft, is_write=True),
    )
}
