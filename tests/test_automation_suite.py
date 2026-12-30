from datetime import UTC, datetime, timedelta
from pathlib import Path

from quality.automations import (
    AUTOMATIONS,
    beginner_issue_supply,
    classify_provider_health,
    compare_deployment_versions,
    diff_model_watch,
    diff_retrieval_traces,
    find_waiting_assignment_requests,
    simulate_streamlit_state,
    verify_release_assets,
)


def test_all_twenty_automations_are_registered():
    assert len(AUTOMATIONS) == 20
    assert "live_journey_visual_recorder" in AUTOMATIONS
    assert "shadow_retrieval_tuner" in AUTOMATIONS


def test_deployment_version_sentinel_detects_drift():
    report = compare_deployment_versions(
        {"repository": "1.6.0", "github_release": "1.6.0", "pypi": "1.5.0", "live_app": None}
    )
    assert report["in_sync"] is False
    assert report["missing"] == ["live_app"]


def test_provider_health_classifier():
    assert classify_provider_health(401, "invalid api key") == "invalid_credentials"
    assert classify_provider_health(404, "model not found") == "missing_model"
    assert classify_provider_health(429) == "rate_limited"
    assert classify_provider_health(200) == "available"


def test_retrieval_trace_differ_reports_rank_movement():
    baseline = [{"question": "q", "bm25_order": [0, 1], "lexical_order": [0, 1], "fused_order": [0, 1]}]
    current = [{"question": "q", "bm25_order": [1, 0], "lexical_order": [0, 1], "fused_order": [1, 0]}]
    changes = diff_retrieval_traces(baseline, current)
    assert {change["change"] for change in changes} == {"bm25_order", "fused_order"}


def test_streamlit_state_property_simulation_has_no_violations():
    assert simulate_streamlit_state(seed=11, steps=300)["violations"] == []


def test_assignment_request_watcher_flags_old_requests():
    now = datetime(2026, 12, 30, tzinfo=UTC)
    issues = [
        {
            "number": 42,
            "title": "Improve docs",
            "assignees": [],
            "comments": [
                {
                    "body": "I would like to work on this issue. Please assign it to me.",
                    "author": "contributor",
                    "created_at": (now - timedelta(hours=30)).isoformat(),
                }
            ],
        }
    ]
    waiting = find_waiting_assignment_requests(issues, now=now)
    assert waiting[0]["issue"] == 42
    assert waiting[0]["waiting_hours"] == 30.0


def test_beginner_issue_supply_counts_unassigned_only():
    report = beginner_issue_supply(
        [
            {"labels": ["good first issue", "docs"], "assignees": []},
            {"labels": ["good first issue", "ui"], "assignees": ["someone"]},
            {"labels": ["bug"], "assignees": []},
        ],
        floor=2,
    )
    assert report["open_unassigned_beginner_issues"] == 1
    assert report["below_floor"] is True
    assert report["by_area"] == {"docs": 1}


def test_model_watch_diff_detects_removal_and_price_change():
    baseline = {"a": {"price": 1}, "b": {"price": 2}}
    current = {"a": {"price": 3}}
    changes = diff_model_watch(baseline, current)
    assert {change["change"] for change in changes} == {"metadata_changed", "removed"}


def test_release_asset_verifier_checks_files_and_checksums(tmp_path: Path):
    import hashlib

    wheel = tmp_path / "advanced_hybrid_rag-1.6.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    source = tmp_path / "advanced_hybrid_rag-1.6.0.tar.gz"
    source.write_bytes(b"source")
    sbom = tmp_path / "sbom.spdx.json"
    sbom.write_text("{}", encoding="utf-8")
    lines = []
    for path in (wheel, source, sbom):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (tmp_path / "sha256sums.txt").write_text("\n".join(lines), encoding="utf-8")
    report = verify_release_assets(tmp_path, "1.6.0")
    assert all(report["checks"].values())
    assert all(report["checksum_results"].values())
