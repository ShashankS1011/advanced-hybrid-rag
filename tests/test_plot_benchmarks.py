import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_benchmarks.py"


def run_plot(source, output):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output)],
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("hit_key", "k", "expected", "absent"),
    [
        ("rank1_hit_rate", 4, "Rank-1 Hit", "Page Hit"),
        ("page_hit_rate", 7, "Page Hit@7", "Rank-1 Hit"),
    ],
)
def test_plot_report(tmp_path, hit_key, k, expected, absent):
    rows = [
        {"strategy": "A & B <hybrid>", "evidence_recall": 0.75, hit_key: 0.5, "mrr": 0.625, "avg_latency_ms": 12.34},
        {"strategy": "Dense", "evidence_recall": 0, hit_key: 0, "mrr": 0, "avg_latency_ms": 0},
    ]
    report = {"top_k": k, "results": rows}
    if hit_key == "rank1_hit_rate":
        report["suite"] = "public"
        rows[0]["misses"] = [{"question": "private question"}]
    else:
        report["document"] = "private path"
    source, output = tmp_path / "report.json", tmp_path / "comparison.svg"
    source.write_text(json.dumps(report), encoding="utf-8")

    result = run_plot(source, output)
    assert result.returncode == 0, result.stderr
    root = ET.parse(output).getroot()
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    labels = " ".join(node.text or "" for node in root.findall(".//{*}text"))
    for label in ("A & B <hybrid>", "Dense", f"Evidence Recall@{k}", expected, f"MRR@{k}", "Latency", "12.34", "0.625"):
        assert label in labels
    assert "75.00%" in labels and "50.00%" in labels
    assert absent not in labels
    assert "private" not in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("report", [{"total_samples": 8}, {"results": [], "top_k": 4}])
def test_not_a_comparison(tmp_path, report):
    source, output = tmp_path / "report.json", tmp_path / "comparison.svg"
    source.write_text(json.dumps(report), encoding="utf-8")
    result = run_plot(source, output)
    assert result.returncode != 0
    assert "results" in result.stderr
    assert not output.exists()


def test_does_not_overwrite_input(tmp_path):
    row = {"strategy": "Dense", "evidence_recall": 1, "page_hit_rate": 1, "mrr": 1, "avg_latency_ms": 0}
    report = json.dumps({"top_k": 2, "results": [row]})
    source = tmp_path / "report.json"
    source.write_text(report, encoding="utf-8")
    assert run_plot(source, source).returncode != 0
    assert source.read_text(encoding="utf-8") == report
