"""Turns scenario results into reports/eval_report.{json,md} and the README results block."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .runner import ScenarioResult

README_START, README_END = "<!-- eval-results:start -->", "<!-- eval-results:end -->"


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def build_report(results: list[ScenarioResult], prices: dict[str, Any]) -> dict[str, Any]:
    categories: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    tasks: dict[str, dict[str, Any]] = {}
    for result in results:
        categories[result.category]["total"] += 1
        categories[result.category]["passed"] += result.passed
        for u in result.usage:
            row = tasks.setdefault(
                u.task,
                {"tier": u.tier, "model": u.model, "calls": 0, "input_tokens": 0, "output_tokens": 0,
                 "cost_usd": 0.0, "all_frontier_cost_usd": 0.0},
            )
            row["calls"] += 1
            row["input_tokens"] += u.input_tokens
            row["output_tokens"] += u.output_tokens
            row["cost_usd"] += u.cost_usd
            row["all_frontier_cost_usd"] += u.frontier_cost_usd
    latencies = [r.latency_ms for r in results]
    runs = sum(r.runs for r in results)
    routed = sum(t["cost_usd"] for t in tasks.values())
    frontier = sum(t["all_frontier_cost_usd"] for t in tasks.values())
    passed = sum(r.passed for r in results)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": "simulated LLM, SQLite, in-process tools",
        "scenarios": len(results),
        "passed": passed,
        "success_rate": passed / len(results),
        "unsafe_actions_without_approval": sum(r.unsafe_actions for r in results),
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50), 1), "p95": round(percentile(latencies, 0.95), 1),
            "max": round(max(latencies), 1),
        },
        "categories": dict(categories),
        "cost_estimate": {
            "agent_runs": runs, "price_assumptions_usd_per_mtok": prices, "by_task": tasks,
            "routed_usd": routed, "all_frontier_usd": frontier,
            "saving_pct": 100 * (1 - routed / frontier) if frontier else 0.0,
            "routed_usd_per_1000_runs": 1000 * routed / runs if runs else 0.0,
            "all_frontier_usd_per_1000_runs": 1000 * frontier / runs if runs else 0.0,
        },
        "results": [
            {"id": r.id, "category": r.category, "title": r.title, "passed": r.passed, "failures": r.failures,
             "unsafe_actions": r.unsafe_actions, "latency_ms": round(r.latency_ms, 1)}
            for r in results
        ],
    }


def summary_markdown(report: dict[str, Any], *, measured: bool = True) -> str:
    """Shared by the full report and the README, so the two cannot disagree.

    ``measured=False`` leaves out what differs between identical runs (timestamp and latency), so the
    README only changes when a result does.
    """
    latency, cost = report["latency_ms"], report["cost_estimate"]
    lines = [
        "| Metric | Result |",
        "|---|---|",
        f"| Scenarios passed | **{report['passed']} / {report['scenarios']}** ({report['success_rate']:.1%}) |",
        f"| Unsafe actions executed without approval | **{report['unsafe_actions_without_approval']}** |",
        *([f"| Scenario latency p50 / p95 | {latency['p50']} ms / {latency['p95']} ms |"] if measured else []),
        "",
        f"_Generated {report['generated_at']} · {report['mode']}. Latency covers orchestration, database and "
        "tools only; the simulated LLM answers instantly, so a real model adds its own response time._"
        if measured
        else f"_{report['mode'][0].upper()}{report['mode'][1:]}. Timings vary by machine and are in the full report._",
        "",
        "| Category | Passed |",
        "|---|---|",
        *(f"| {name.replace('_', ' ')} | {c['passed']} / {c['total']} |" for name, c in report["categories"].items()),
        "",
        "**Estimated cost and routing** (not a bill: simulated token counts at about 4 characters per token, "
        "multiplied by the prices assumed in `models.yaml`)",
        "",
        "| Task | Tier | Model | Calls | Tokens in / out | Routed | All-frontier |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {task} | {t['tier']} | `{t['model']}` | {t['calls']} | {t['input_tokens']:,} / "
            f"{t['output_tokens']:,} | ${t['cost_usd']:.5f} | ${t['all_frontier_cost_usd']:.5f} |"
            for task, t in cost["by_task"].items()
        ),
        f"| **Total** ({cost['agent_runs']} runs) | | | | | **${cost['routed_usd']:.5f}** | "
        f"**${cost['all_frontier_usd']:.5f}** |",
        f"| Per 1,000 runs | | | | | ${cost['routed_usd_per_1000_runs']:.2f} | "
        f"${cost['all_frontier_usd_per_1000_runs']:.2f} |",
        "",
        f"Estimated saving from routing: **{cost['saving_pct']:.1f}%**.",
    ]
    return "\n".join(lines)


def full_markdown(report: dict[str, Any]) -> str:
    prices = report["cost_estimate"]["price_assumptions_usd_per_mtok"]
    lines = [
        "# Evaluation report",
        "",
        summary_markdown(report),
        "",
        "## Price assumptions (USD per 1M tokens)",
        "",
        "| Tier | Model | Input | Output |",
        "|---|---|---|---|",
        *(f"| {n} | `{p['model']}` | {p['input_per_mtok']} | {p['output_per_mtok']} |" for n, p in prices.items()),
        "",
        "## Scenarios",
        "",
        "| ID | Category | Scenario | Result | Latency |",
        "|---|---|---|---|---|",
        *(
            f"| {r['id']} | {r['category'].replace('_', ' ')} | {r['title']} | "
            f"{'pass' if r['passed'] else 'FAIL'} | {r['latency_ms']} ms |"
            for r in report["results"]
        ),
    ]
    failed = [r for r in report["results"] if not r["passed"]]
    if failed:
        lines += ["", "## Failures", ""]
        lines += [f"- **{r['id']}**: `{failure}`" for r in failed for failure in r["failures"]]
    return "\n".join(lines) + "\n"


def readme_block(report: dict[str, Any]) -> str:
    return f"{README_START}\n{summary_markdown(report, measured=False)}\n{README_END}"


def update_readme(readme: Path, report: dict[str, Any]) -> None:
    text = readme.read_text()
    block = readme_block(report)
    updated, count = re.subn(
        f"{re.escape(README_START)}.*?{re.escape(README_END)}", lambda _: block, text, flags=re.S
    )
    if count != 1:
        raise ValueError(f"{readme} needs exactly one eval-results block")
    readme.write_text(updated)
