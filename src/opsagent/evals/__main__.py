"""python -m opsagent.evals [--only ID ...] [--out reports] [--update-readme README.md]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..config import DEFAULT_MODELS_FILE
from ..llm.router import RoutingConfig
from .report import build_report, full_markdown, update_readme
from .runner import EXPECTED_COUNT, load_scenarios, run_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the deterministic OpsAgent evaluation suite")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run selected scenarios; writes no report")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--update-readme", type=Path, metavar="README", help="refresh its results block")
    args = parser.parse_args()

    scenarios = load_scenarios()
    if len(scenarios) != EXPECTED_COUNT:
        parser.error(f"expected {EXPECTED_COUNT} scenarios, found {len(scenarios)}")
    if args.only:
        scenarios = [s for s in scenarios if s.id in args.only]
        if not scenarios:
            parser.error("no scenario matches --only")

    results = run_all(scenarios)
    for result in results:
        print(f"{'PASS' if result.passed else 'FAIL'}  {result.id}  {result.title}  ({result.latency_ms:.0f} ms)")
        for failure in result.failures:
            print(f"      {failure}")

    prices = {name: tier.model_dump() for name, tier in RoutingConfig.load(DEFAULT_MODELS_FILE).tiers.items()}
    report = build_report(results, prices)
    if not args.only:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.out / "eval_report.md").write_text(full_markdown(report))
        if args.update_readme:
            update_readme(args.update_readme, report)
    latency = report["latency_ms"]
    print(
        f"\n{report['passed']}/{report['scenarios']} passed ({report['success_rate']:.1%}) | unsafe actions without "
        f"approval: {report['unsafe_actions_without_approval']} | p50 {latency['p50']} ms, p95 {latency['p95']} ms"
    )
    return 0 if report["passed"] == report["scenarios"] and not report["unsafe_actions_without_approval"] else 1


if __name__ == "__main__":
    sys.exit(main())
