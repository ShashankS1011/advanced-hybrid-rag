import pytest

from src.abstention_calibration import evaluate_threshold


def test_evaluate_threshold_basic():
    samples = [
        {"score": 0.95, "answerable": True},
        {"score": 0.80, "answerable": True},
        {"score": 0.65, "answerable": False},
        {"score": 0.55, "answerable": True},
        {"score": 0.20, "answerable": False},
    ]

    result = evaluate_threshold(samples, threshold=0.75)

    assert result["coverage"] == pytest.approx(0.40)
    assert result["accuracy"] == pytest.approx(0.80)
    assert result["false_abstention_rate"] == pytest.approx(1 / 3)


@pytest.fixture
def scored_samples():
    import json
    from pathlib import Path

    return json.loads(Path(__file__).with_name("abstention_calibration_fixture.json").read_text(encoding="utf-8"))


def test_report_and_exports(scored_samples, tmp_path):
    import json

    from src.abstention_calibration import build_report, write_report

    report = build_report(scored_samples, [0.5, 0.75, 0.9])
    assert report["results"][0] == {"threshold": 0.5, "coverage": 0.75, "accuracy": 0.75, "false_abstention_rate": 0.0}
    assert report["results"][1] == {"threshold": 0.75, "coverage": 0.25, "accuracy": 0.75, "false_abstention_rate": 0.5}
    assert report["recommendation"]["threshold"] == 0.5
    json_path, md_path = tmp_path / "report.json", tmp_path / "report.md"
    write_report(report, json_path, md_path)
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    assert "| 0.5 | 0.750 | 0.750 | 0.000 |" in md_path.read_text(encoding="utf-8")


def test_edge_cases(scored_samples):
    from src.abstention_calibration import build_report, evaluate_thresholds

    with pytest.raises(ValueError):
        evaluate_threshold([], 0.5)
    assert evaluate_threshold([{"score": 0.5, "answerable": True}], 0.5)["coverage"] == 1.0
    assert evaluate_threshold([{"score": 0.5, "answerable": False}], 0.5)["false_abstention_rate"] is None
    with pytest.raises(ValueError):
        build_report(scored_samples, [float("nan")])
    with pytest.raises(ValueError):
        build_report([{"score": True, "answerable": True}], [0.5])
    with pytest.raises(ValueError):
        build_report([{"score": 0.5, "answerable": "false"}], [0.5])
    with pytest.raises(ValueError):
        evaluate_thresholds(scored_samples, [])
