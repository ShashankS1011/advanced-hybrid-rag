"""Offline tests for the Streamlit health probe."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUTH_LOCATION = (
    "https://share.streamlit.io/-/auth/app?redirect_uri="
    "https%3A%2F%2Fexample.streamlit.app%2F_stcore%2Fhealth"
)


def load_probe():
    spec = importlib.util.spec_from_file_location(
        "check_streamlit_health",
        ROOT / "scripts" / "check_streamlit_health.py",
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load_probe()


def test_ok_body_is_healthy():
    outcome = probe.classify(200, "ok\n", None)
    assert outcome.result is probe.ProbeResult.HEALTHY


def test_private_app_redirect_is_reported_as_private():
    outcome = probe.classify(303, "", AUTH_LOCATION)
    assert outcome.result is probe.ProbeResult.PRIVATE


@pytest.mark.parametrize(
    ("status", "body", "location"),
    [
        (200, "starting", None),
        (302, "", "https://example.com/-/auth/app"),
        (303, "", "https://share.streamlit.io/somewhere/else"),
        (303, "", "http://share.streamlit.io/-/auth/app"),
        (404, "not found", None),
        (503, "unavailable", None),
    ],
)
def test_other_responses_fail(status, body, location):
    outcome = probe.classify(status, body, location)
    assert outcome.result is probe.ProbeResult.FAILED


def test_main_succeeds_with_a_warning_for_a_private_app(monkeypatch, capsys):
    monkeypatch.setattr(
        probe,
        "probe_once",
        lambda url, timeout=30.0: probe.ProbeOutcome(
            probe.ProbeResult.PRIVATE,
            "app is private",
        ),
    )
    assert probe.main(["https://example.streamlit.app", "--delay", "0"]) == 0
    output = capsys.readouterr().out
    assert "::warning::" in output
    assert "cannot verify app health" in output


def test_main_fails_after_the_configured_attempts(monkeypatch):
    calls = []

    def failing_probe(url, timeout=30.0):
        calls.append(url)
        return probe.ProbeOutcome(probe.ProbeResult.FAILED, "boom")

    monkeypatch.setattr(probe, "probe_once", failing_probe)
    result = probe.main(
        ["https://example.streamlit.app/", "--attempts", "2", "--delay", "0"]
    )
    assert result == 1
    assert calls == ["https://example.streamlit.app/_stcore/health"] * 2
