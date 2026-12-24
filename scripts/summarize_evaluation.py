"""Render a Markdown summary from a retrieval comparison report.

Reads the JSON written by ``python -m src.evaluate --compare`` and fails
when the best strategy recall drops below the configured floor, so the
scheduled evaluation report doubles as a regression gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRICS = ("evidence_recall", "page_hit_rate", "mrr", "avg_latency_ms")


def validate(report: dict) -> list[dict]:
    results = report.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("report has no results list")
    for row in results:
        if not isinstance(row, dict) or not row.get("strategy"):
            raise ValueError("each result needs a strategy name")
        for metric in METRICS:
            value = row.get(metric)
            if not isinstance(value, (int, float)):
                raise ValueError(f"result {row['strategy']} is missing numeric {metric}")
        for metric in ("evidence_recall", "page_hit_rate", "mrr"):
            if not 0.0 <= float(row[metric]) <= 1.0:
                raise ValueError(f"result {row['strategy']} has {metric} outside 0 to 1")
    return results


def render(report: dict, recall_floor: float = 0.40) -> str:
    results = validate(report)
    best_recall = max(float(row["evidence_recall"]) for row in results)
    lines = [
        "### Scheduled Evaluation Report",
        "",
        "| Strategy | Evidence Recall | Page Hit | MRR | Avg Latency |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            f"| {row['strategy']} | {float(row['evidence_recall']):.2%} | "
            f"{float(row['page_hit_rate']):.2%} | {float(row['mrr']):.4f} | "
            f"{float(row['avg_latency_ms']):.2f} ms |"
        )
    lines.extend(
        [
            "",
            f"Best evidence recall is **{best_recall:.2%}**. The scheduled floor is {recall_floor:.0%}.",
        ]
    )
    if best_recall < recall_floor:
        raise ValueError(f"best evidence recall {best_recall:.2%} is below the {recall_floor:.0%} floor")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--recall-floor", type=float, default=0.40)
    parser.add_argument("--summary", type=Path, help="append Markdown to this file, for example GITHUB_STEP_SUMMARY")
    args = parser.parse_args(argv)

    report = json.loads(args.input.read_text(encoding="utf-8"))
    try:
        markdown = render(report, recall_floor=args.recall_floor)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(markdown, end="")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
