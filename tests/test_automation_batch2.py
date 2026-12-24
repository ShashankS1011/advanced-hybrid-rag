"""Offline tests for the automation batch 2 scripts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rules = load_script("automation_rules")
drift = load_script("check_embedding_drift")
summary = load_script("summarize_evaluation")


@pytest.mark.parametrize(
    ("additions", "deletions", "expected"),
    [
        (0, 0, "size/XS"),
        (9, 0, "size/XS"),
        (10, 0, "size/S"),
        (30, 19, "size/S"),
        (100, 99, "size/M"),
        (200, 0, "size/L"),
        (499, 0, "size/L"),
        (500, 0, "size/XL"),
    ],
)
def test_size_label_thresholds(additions, deletions, expected):
    assert rules.size_label(additions, deletions) == expected


def test_size_label_rejects_negative():
    with pytest.raises(ValueError):
        rules.size_label(-1, 0)


def test_triage_labels_use_existing_labels():
    labels = rules.triage_labels("[Bug]: Streamlit traceback in workflow", "pytest coverage dropped")
    assert "python" in labels
    assert "github_actions" in labels
    assert "testing" in labels


def test_triage_labels_quiet_for_plain_text():
    assert rules.triage_labels("Add EPUB ingestion") == []


def test_duplicate_score():
    assert rules.duplicate_score("Add EPUB ingestion support", "EPUB ingestion support") > 0.5
    assert rules.duplicate_score("Add EPUB ingestion", "Fix Docker build") == 0.0


def test_embedding_drift_offline_probes_pass():
    report = drift.evaluate(drift.hashing_embedder)
    assert report["passed"] is True
    assert report["deterministic"] is True
    assert report["dimension"] == 512
    assert report["margin"] >= report["required_margin"]


def test_embedding_drift_rejects_constant_vectors():
    report = drift.evaluate(lambda texts: [[1.0] * 64 for _ in texts])
    assert report["passed"] is False


def test_embedding_baseline_round_trip():
    report = drift.evaluate(drift.hashing_embedder)
    baseline = {"model": "hashing-offline", "dimension": report["dimension"], "centroid": report["centroid"]}
    assert drift.check_baseline(report, baseline, "hashing-offline") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        drift.check_baseline(report, baseline, "other-model")


def sample_report(recall: float) -> dict:
    return {
        "results": [
            {
                "strategy": "Adaptive Hybrid",
                "evidence_recall": recall,
                "page_hit_rate": 0.8,
                "mrr": 0.75,
                "avg_latency_ms": 12.5,
            }
        ]
    }


def test_evaluation_summary_renders():
    markdown = summary.render(sample_report(0.75))
    assert "Adaptive Hybrid" in markdown
    assert "75.00%" in markdown


def test_evaluation_summary_floor():
    with pytest.raises(ValueError):
        summary.render(sample_report(0.10))


def test_evaluation_summary_rejects_bad_metrics():
    report = sample_report(1.5)
    with pytest.raises(ValueError):
        summary.render(report)
    with pytest.raises(ValueError):
        summary.render({"results": []})
