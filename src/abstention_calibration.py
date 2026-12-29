"""Evaluate abstention thresholds against labeled retrieval scores."""


def evaluate_threshold(
    samples: list[dict[str, float | bool]],
    threshold: float,
) -> dict[str, float | None]:
    """Compute decision metrics for a single retrieval threshold."""
    if not samples:
        raise ValueError("Samples must not be empty.")

    tp = fp = tn = fn = 0

    for sample in samples:
        score = sample["score"]
        answerable = sample["answerable"]

        if score >= threshold and answerable:
            tp += 1
        elif score >= threshold and not answerable:
            fp += 1
        elif score < threshold and answerable:
            fn += 1
        else:
            tn += 1

    total = len(samples)

    return {
        "coverage": (tp + fp) / total,
        "accuracy": (tp + tn) / total,
        "false_abstention_rate": fn / (tp + fn) if tp + fn else None,
    }


def evaluate_thresholds(samples, thresholds) -> list[dict[str, float | None]]:
    """Evaluate each candidate threshold in input order."""
    if not thresholds:
        raise ValueError("At least one threshold is required.")
    return [{"threshold": threshold, **evaluate_threshold(samples, threshold)} for threshold in thresholds]


def build_report(samples, thresholds) -> dict[str, object]:
    """Build a deterministic report for a labeled, scored question set."""
    import math

    if not samples or not thresholds:
        raise ValueError("Samples and thresholds must not be empty.")
    for row in samples:
        if not isinstance(row, dict) or type(row.get("answerable")) is not bool:
            raise ValueError("Each sample needs a boolean answerable label.")
        score = row.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Each sample needs a finite numeric score.")
    if {row["answerable"] for row in samples} != {True, False}:
        raise ValueError("The labeled set must contain both classes.")
    if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in thresholds):
        raise ValueError("Thresholds must be finite numbers.")
    results = evaluate_thresholds(samples, thresholds)
    chosen = max(results, key=lambda row: (row["accuracy"], row["coverage"], -row["threshold"]))
    reason = (
        f"Selected {chosen['threshold']} for highest decision accuracy; ties prefer coverage, then lower thresholds."
    )
    return {"sample_count": len(samples), "results": results, "recommendation": {**chosen, "reason": reason}}


def write_report(report, json_path, markdown_path) -> None:
    """Write the same report as JSON and Markdown."""
    import json
    from pathlib import Path

    Path(json_path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Abstention calibration",
        "",
        f"Samples: {report['sample_count']}",
        "",
        "| Threshold | Coverage | Decision accuracy | False abstention |",
        "| --- | --- | --- | --- |",
    ]
    for row in report["results"]:
        lines.append(
            f"| {row['threshold']} | {row['coverage']:.3f} | {row['accuracy']:.3f} | {row['false_abstention_rate']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            report["recommendation"]["reason"],
            "",
            "Higher thresholds can lower coverage and increase false abstention; lower thresholds can admit unanswerable questions.",
            "",
        ]
    )
    Path(markdown_path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Calibrate abstention from labeled scores.")
    parser.add_argument("dataset", help="JSON array of scored, labeled questions")
    parser.add_argument("--thresholds", type=float, nargs="+", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    samples = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    write_report(build_report(samples, args.thresholds), args.json, args.markdown)


if __name__ == "__main__":
    main()
