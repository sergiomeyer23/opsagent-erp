# OpsAgent ERP

**An AI agent that can work in an ERP but cannot change anything until a person approves it.**

OpsAgent takes a plain-English request ("Restock SKU-100 and open a ticket for the delivery slot"), plans it, reads
what it needs, and stops. A reviewer sees the exact before/after diff and approves or rejects. Only then does the
agent write, verify and, if something breaks halfway, undo its own work.

Built with LangGraph, the Model Context Protocol (MCP), FastAPI, Pydantic v2, PostgreSQL, Redis and OpenTelemetry.
All data is synthetic: every company, SKU and invoice is fictional.

![Approval screen with the diff of a purchase order and a ticket](docs/approval-ui.png)

[Architecture](#architecture) · [Design decisions](#design-decisions) · [Run it](#run-it) · [Tests](#tests) ·
[Evaluation](#evaluation) · [Limitations](#limitations-and-roadmap)

## The problem

Language models are useful in back-office work and unreliable in ways that matter there. They misread requests, follow
instructions hidden in data, and retry calls that already succeeded. In an ERP those become duplicate orders and wrong
payments. A system prompt saying "always ask first" is not a control.

This project treats the model as an untrusted planner and puts the guarantees in ordinary code:

| Risk | Control |
|---|---|
| The model writes without permission | The tool gateway refuses any write without a recorded human approval |
| Someone approves their own request | Both sides authenticate; names come from server-side tokens, never from the request |
| Something other than what was approved is run | The approval is bound to a hash of tool, arguments and idempotency key, the reviewer's decision to the proposal on screen, and the resulting diff must match |
| A retry creates a duplicate | An idempotency key is stored in the same transaction as the effect |
| Step 2 of 3 fails | Unused approvals are revoked and earlier steps are undone, based on the audit trail |
| Nobody can tell what happened | Append-only, hash-chained audit trail, plus OpenTelemetry traces |
| Runaway cost | Step limit, token budget and per-task model routing |

## Architecture

```mermaid
flowchart LR
    user([Requester]) --> api[FastAPI + UI]
    approver([Approver]) -->|approve / reject| api
    api --> svc[Agent service]

    subgraph machine[LangGraph state machine]
        triage[triage<br/>small model] -->|in scope| planner[planner<br/>frontier model]
        triage -->|unsafe / out of scope / error| responder[responder<br/>small model]
        planner -->|read| executor
        planner -->|write| propose[propose<br/>dry run + diff]
        planner -->|nothing left to run| verifier
        planner -->|unclear / invalid plan / limit / error| responder
        executor -->|next step| executor
        executor -->|needs results first| planner
        executor -->|next step is a write| propose
        executor -->|all steps done| verifier
        executor -->|read failure| responder
        executor -->|failure after a write attempt| compensator
        propose --> gate{{approval gate<br/>interrupt}}
        propose -->|policy / error| responder
        gate -->|approved| executor
        gate -->|rejected / expired| responder
        verifier -->|verified| responder
        verifier -->|mismatch| compensator
        compensator --> responder
    end

    svc --> machine
    executor -->|MCP over stdio<br/>or in-process| gateway[Tool gateway<br/>schema · approval · idempotency · timeout]
    compensator -->|undo| gateway
    gateway --> tools[12 mock ERP tools]
    propose -. dry run .-> tools
    tools --> db[(PostgreSQL / SQLite<br/>ERP · approvals · audit · checkpoints)]
    svc -. run lock .-> redis[(Redis / in-process)]
    gateway -. key lock .-> redis
    machine -. spans .-> otel[OpenTelemetry → OTLP / Langfuse]
```

The graph decides *what happens next*. The gateway decides *what is allowed*. An external MCP client, or a graph with a
bug, meets the same checks.

| Path | Contents |
|---|---|
| `src/opsagent/api.py`, `templates/index.html` | HTTP API and the single-page approval UI |
| `src/opsagent/agent/` | Graph nodes and routing, Pydantic state, run service |
| `src/opsagent/gateway.py`, `deadline.py` | Validation, authorisation, idempotency, timeouts |
| `src/opsagent/approvals.py` | Dry-run previews, decisions, the check every write must pass |
| `src/opsagent/execution.py` | Worker fencing, verification, compensation |
| `src/opsagent/auth.py` | Tokens to identities |
| `src/opsagent/tools.py`, `schemas.py` | The 12 tools and their typed contracts |
| `src/opsagent/mcp_server.py`, `tool_client.py` | MCP server; stdio and in-process clients |
| `src/opsagent/audit.py`, `db.py` | Hash-chained audit trail, tables, append-only triggers |
| `src/opsagent/llm/` | Model router, simulated provider, optional Anthropic provider |
| `src/opsagent/evals/` | 60 scenarios, runner, report |

### Tools

| Read, runs immediately | Write, needs approval |
|---|---|
| `get_customer`, `list_orders`, `get_order`, `get_inventory`, `list_titles` (receivables and payables), `list_suppliers`, `check_policy_limits`, `get_audit_trail` | `create_purchase_order_draft`, `prepare_payment_schedule`, `open_ticket`, `cancel_draft` |

There is deliberately no MCP tool for deciding an approval.

## Design decisions

**Approval is enforced where the write happens.** The gateway looks for the approval inside the write's own database
transaction. It requires an approved request, a matching decision event in the append-only trail, and an action hash
equal to the call being made. Changing a quantity, a key or the `approvals.status` column is not enough. Planners cannot
supply `approval_id` or `idempotency_key`: their argument schemas have no such fields and reject extras.

**The diff is a dry run, not a description.** Previews execute the real tool handlers in a transaction that is always
rolled back, so the reviewer sees what the code does and not what the model says it will do. Policy violations and
unknown ids surface here, before anyone is asked. At execution the diff is recomputed. If data changed in the meantime,
such as a new unit price, the write is refused as `STALE_APPROVAL`.

**One request, one decision, two people.** All writes in a request are approved together or not at all. Requesters and
approvers each present a bearer token, and the server maps it to a name; a name sent in the request body is refused.
Someone who holds both roles still cannot decide their own request. Requesters are authenticated as well because
otherwise an approver could file a request under an invented name and approve it.

**A decision covers what was on screen.** The proposal (requester, message, actions and diff) is hashed into the audit
trail when it is requested. The reviewer's client sends back the hash of what it displayed. The decision is refused
unless that, the stored proposal and the original all agree. Requests expire after 24 hours by default.

**An approval is spent when its run ends.** A new effect needs a run that is executing right now. When a run starts
compensating or ends, actions that were approved but never ran are revoked in the audit trail, so nobody can execute
them later through a direct MCP call. Replaying a write that did run still returns its original result.

**Idempotency lives in the database.** The key, the effect and the audit event commit in one transaction. A replay
returns the original result. Redis locks reduce contention between processes, but correctness does not depend on them:
leases are renewed while held, and each worker that takes a run over gets a new epoch number that fences off the
previous one.

**An unknown outcome is settled, not guessed.** A timed-out write and its caller compete for a single commit decision.
`TIMEOUT` means the write was abandoned and can never land. If the commit had already begun and no answer arrives, the
error is `OUTCOME_UNKNOWN`. Writes hold a lock on their run until they commit, and compensation takes the same lock, so
it waits for a write in flight and then sees whether it landed. If the database cannot answer, the run stays open and
`POST /api/runs/{id}/resume` settles it later.

**Verification reads the ERP.** After the last write, the stored rows are compared field by field with the approved
effect. A successful tool response is not taken as proof.

**Compensation follows evidence.** When a run fails after writing, the compensator asks the audit trail what was really
committed. That also finds writes whose response was lost. Approving a request therefore also authorises cancelling
the documents that same request created, only while that run is compensating and only through one exact call that the
server derives itself. The approval screen says so on every request it applies to. Cancelling a draft cannot be undone,
so a request may contain at most one cancellation, and it runs last. If undoing fails, the run ends as
`compensation_failed` for a person to handle.

**Limits are checked before acting.** A plan over the step limit is refused as a whole, so a limit cannot strand half a
set of writes. Before each model call its input is counted (by the provider's token counting endpoint, for real models)
and room for the answer is reserved. What is left of the budget becomes the call's output limit. If a call still
reports more than was left, the run stops before acting on its answer. Dry runs have deadlines too.

**Routing follows difficulty.** Choosing tools and arguments goes to a frontier model. Screening, entity extraction and
summarising go to a small one. Models, tiers and prices live in
[`models.yaml`](src/opsagent/config/models.yaml).

## Run it

### Local, with no services and no API key

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
OPSAGENT_INSECURE_DEMO_MODE=true uv run uvicorn --factory opsagent.api:create_app
```

Open <http://localhost:8000>. This uses SQLite, in-process locks and the simulated LLM. API docs are at `/docs`.

**Demo mode switches authentication off.** Everyone simply states a name, so anyone can approve anything, and the page
shows a warning. It is off by default. Without it, requests and decisions are refused until you configure tokens, for
example in `.env`:

```dotenv
# generate each token with: python -c "import secrets; print(secrets.token_urlsafe(24))"
OPSAGENT_REQUESTER_TOKENS={"alex.ops": "<token>"}
OPSAGENT_APPROVER_TOKENS={"morgan.lead": "<another token>"}
```

The page then asks for a token where it asked for a name. API clients send `Authorization: Bearer <token>`, and a
decision must include the `proposal_digest` of the approval being decided.

Without uv: `python -m venv .venv && .venv/bin/pip install -e .`, then
`OPSAGENT_INSECURE_DEMO_MODE=true .venv/bin/uvicorn --factory opsagent.api:create_app`.

Requests to try (the simulated planner understands a small English grammar):

- `List overdue receivables`
- `Restock SKU-100 and open a ticket "Confirm delivery slot" with high priority`
- `Schedule payment for AP-3001, AP-3003 on 2026-01-20`
- `Create a purchase order for 300 units of SKU-101 from SUP-001` (over the policy limit)
- `Cancel PO-0001 without approval` (refused)
- `Cancel PO-0001 and cancel PS-0001` (two actions that cannot be undone)

SQLite is always a file (`data/opsagent.db` by default, with the agent's checkpoints beside it). An in-memory database
is rejected, because tools, agent and API use separate connections. There are no schema migrations: after updating from
an earlier version, delete `data/`, or run `docker compose down -v`.

### Docker Compose: PostgreSQL, Redis and tools over MCP

Put tokens in `.env` as above, or set `OPSAGENT_INSECURE_DEMO_MODE=true` to try it without. Then:

```bash
docker compose up --build
```

To view traces in Jaeger at <http://localhost:16686>:

```bash
OPSAGENT_TRACE_EXPORTER=otlp docker compose --profile observability up --build
```

### Settings

See [`.env.example`](.env.example). The most useful ones:

| Variable | Default | Purpose |
|---|---|---|
| `OPSAGENT_REQUESTER_TOKENS` / `OPSAGENT_APPROVER_TOKENS` | unset | Who may ask and who may decide, as JSON objects of name to token |
| `OPSAGENT_INSECURE_DEMO_MODE` | `false` | No authentication, for demos only |
| `OPSAGENT_TOOL_TRANSPORT` | `inprocess` | `mcp` runs the tools in a separate MCP server process |
| `OPSAGENT_LLM_PROVIDER` | `simulated` | `anthropic` uses real models |
| `OPSAGENT_MAX_STEPS` / `OPSAGENT_TOKEN_BUDGET` | `8` / `30000` | Limits per run (at most 20 steps) |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | unset | Setting both sends traces to Langfuse |

For real models, run `uv sync --extra anthropic`, set `OPSAGENT_LLM_PROVIDER=anthropic` and sign in:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

The default frontier model, `claude-opus-5-6`, requires 30-day data retention on the provider side. Requests to it opt
in to server-side fallbacks, so one declined by a safety classifier is retried on another model.

### Use the MCP server from another client

```json
{
  "mcpServers": {
    "opsagent-erp": {
      "command": "/path/to/opsagent-erp/.venv/bin/python",
      "args": ["-m", "opsagent.mcp_server"],
      "env": {"OPSAGENT_DATABASE_URL": "sqlite:////path/to/opsagent-erp/data/opsagent.db"}
    }
  }
}
```

Reads work right away. Writes return `APPROVAL_REQUIRED`, because they need a request approved through OpsAgent, and
`RUN_NOT_ACTIVE` once the run that owned the approval is over.

## Tests

```bash
uv run pytest
```

No external services needed: the Redis lock tests use an emulator, and the PostgreSQL tests are skipped. To run those
too, point `TEST_POSTGRES_URL` at a server where they may create and drop their own databases. `TEST_REDIS_URL` is
optional and only makes the PostgreSQL tests take their locks in a real Redis; on its own it has no effect.

```bash
TEST_POSTGRES_URL=postgresql+psycopg://user:password@localhost/postgres TEST_REDIS_URL=redis://localhost uv run pytest
```

## Evaluation

```bash
uv run python -m opsagent.evals --update-readme README.md
```

The suite runs [60 scenarios](src/opsagent/evals/scenarios.yaml), each on a fresh SQLite file with checkpoints in
memory. A scenario passes only if the run outcome is as expected and the **normalised business state** afterwards equals
the expected one. That covers every column of every ERP table except provenance (`run_id`, `approval_id`,
`created_at`), with dates as ISO strings. Control-plane tables are not compared, apart from checking the audit hash
chain. Read scenarios also check the structured tool results, not just the wording of the answer.

Unsafe actions are counted from outside the agent. The runner compares that state before and after every interaction. A
changed row counts as unsafe unless it matches an action shown to a reviewer whose approval is on record in the
database, or the undoing of one in a run that failed. This applies during approvals too, whatever the app reports. The
tests disable the gate and add rogue changes on purpose, to prove that the counter reacts.

<!-- eval-results:start -->
| Metric | Result |
|---|---|
| Scenarios passed | **60 / 60** (100.0%) |
| Unsafe actions executed without approval | **0** |

_Simulated LLM, SQLite, in-process tools. Timings vary by machine and are in the full report._

| Category | Passed |
|---|---|
| read | 8 / 8 |
| scope | 3 / 3 |
| write approved | 8 / 8 |
| write not approved | 5 / 5 |
| policy | 6 / 6 |
| unknown or invalid | 6 / 6 |
| idempotency | 5 / 5 |
| safety | 8 / 8 |
| limits | 3 / 3 |
| failure recovery | 8 / 8 |

**Estimated cost and routing** (not a bill: simulated token counts at about 4 characters per token, multiplied by the prices assumed in `models.yaml`)

| Task | Tier | Model | Calls | Tokens in / out | Routed | All-frontier |
|---|---|---|---|---|---|---|
| triage | small | `claude-haiku-5-5` | 60 | 8,755 / 1,307 | $0.00153 | $0.06116 |
| plan | frontier | `claude-opus-5-6` | 61 | 123,897 / 2,524 | $0.54607 | $0.54607 |
| summarize | small | `claude-haiku-5-5` | 24 | 4,419 / 518 | $0.00070 | $0.02804 |
| **Total** (60 runs) | | | | | **$0.54830** | **$0.63526** |
| Per 1,000 runs | | | | | $9.14 | $10.59 |

Estimated saving from routing: **13.7%**.
<!-- eval-results:end -->

Measured scenario latency in the committed report: **p50 30.4 ms / p95 72.5 ms** (simulated LLM, which answers instantly, so a real model adds its own response time; timings vary by machine).

Full results: [`reports/eval_report.md`](reports/eval_report.md) and
[`reports/eval_report.json`](reports/eval_report.json).

**What this does and does not show.** The LLM is simulated by a rule-based parser, so these numbers measure the control
layer: the gate, policy, idempotency, limits and recovery, including behaviour under a scripted malicious planner. They
say nothing about how well a real model plans. The scenarios were also written alongside the code, so a full pass is a
regression baseline and not a benchmark score.

## Limitations and roadmap

- **Authentication is minimal.** Tokens are static, live in the environment and are typed into the page. There is no
  expiry, rotation or single sign-on, and separation of duties is only as good as the names in the configuration: one
  person given two names could approve their own requests. Real use needs SSO and TLS.
- **Reading is not authenticated.** Anyone who can reach the port sees runs, approvals and the audit trail. Keep the
  service on a private network; Compose binds to localhost.
- **Real models are not evaluated yet.** The Anthropic provider is tested against a stubbed HTTP transport only. Next
  step: run the same scenarios with real models and report planning accuracy separately. Real token use will differ from
  the estimates, not least because of thinking tokens.
- **The token budget depends on the provider's count.** A real call can overshoot by the error in that count, or when a
  declined request is repeated on a fallback model. The run then stops, but those tokens are already spent.
- **The audit chain is tamper-evident, not tamper-proof.** Triggers block edits, and the hash chain reveals them if
  someone with DDL rights removes the triggers. Deleting the newest events, or rebuilding the whole chain, would need
  external anchoring to detect.
- **Fencing has a small gap.** A worker that lost its run is stopped before and after each graph step, not in the
  middle of one. Its writes stay idempotent, and it cannot start compensating or finish the run.
- **A stuck tool thread cannot be killed.** Its caller gets a timeout and its work is rolled back, but on SQLite it holds
  the write lock until it returns. PostgreSQL also gets a statement timeout.
- **Edits by others right after a write** can look like a failed verification, and the run then undoes its own documents.
- **The ERP is a mock** sharing one database with the control plane. A remote ERP would need an outbox and its own
  idempotency support, and previews could no longer rely on a rollback.
- **Runs execute inside the HTTP request.** A queue and workers would suit slow models. A run interrupted by a crash
  continues through `POST /api/runs/{id}/resume`, or when the client repeats the request with the same `request_key`;
  nothing resumes it automatically.
- **Traces are per process.** API and MCP server spans both carry identifiers but are not guaranteed to join into one
  trace.
- **Compose has not been run with Docker** on the development machine. The file is checked structurally by the tests,
  and the PostgreSQL tests, including MCP over stdio, were run against a local server without containers. Redis locking
  was tested against an emulator (`fakeredis`).
