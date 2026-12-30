"""Run Advanced Hybrid RAG automations and write a JSON report."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quality.automations import (  # noqa: E402
    AUTOMATIONS,
    LOCAL_AUTOMATIONS,
    check_assignment_request_watcher,
    check_beginner_issue_supply,
    check_deployment_version_sentinel,
    check_model_deprecation_pricing_watcher,
    clean_version,
    fetch_json,
    github_issues_with_comments,
    run_automations,
)


def _deployment_versions(repo: str, token: str | None) -> dict[str, str | None]:
    import hybrid_rag

    versions: dict[str, str | None] = {"repository": hybrid_rag.__version__}
    try:
        release = fetch_json(f"https://api.github.com/repos/{repo}/releases/latest", token)
        versions["github_release"] = clean_version(release.get("tag_name"))
    except Exception:
        versions["github_release"] = None
    try:
        pypi = fetch_json("https://pypi.org/pypi/advanced-hybrid-rag/json")
        versions["pypi"] = clean_version((pypi.get("info") or {}).get("version"))
    except Exception:
        versions["pypi"] = None
    versions["live_app"] = clean_version(os.getenv("LIVE_APP_VERSION"))
    versions["container"] = clean_version(os.getenv("CONTAINER_VERSION"))
    versions["docs"] = clean_version(os.getenv("DOCS_VERSION"))
    return versions


def _provider_models() -> dict[str, dict[str, object]]:
    baseline_path = ROOT / "automation" / "model_watch.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return baseline
    try:
        from urllib.request import Request, urlopen

        request = Request(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        )
        with urlopen(request, timeout=30) as response:  # noqa: S310 - fixed provider URL
            payload = json.loads(response.read().decode("utf-8"))
        available = {item["id"] for item in payload.get("data", []) if item.get("id")}
        return {model: metadata for model, metadata in baseline.items() if model in available}
    except Exception:
        return baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List automation names")
    parser.add_argument("--only", nargs="*", choices=sorted(AUTOMATIONS), help="Run only named automations")
    parser.add_argument("--local", action="store_true", help="Run deterministic local automations")
    parser.add_argument("--all", action="store_true", help="Run every registered automation")
    parser.add_argument("--repo", default="ShashankS1011/advanced-hybrid-rag")
    parser.add_argument("--github", action="store_true", help="Fetch GitHub issues for contributor automations")
    parser.add_argument("--deployment", action="store_true", help="Fetch release and PyPI versions")
    parser.add_argument(
        "--model-watch", action="store_true", help="Check configured provider models when a key is present"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "automation" / "report.json")
    args = parser.parse_args()

    if args.list:
        print("\n".join(sorted(AUTOMATIONS)))
        return 0

    names = args.only or (LOCAL_AUTOMATIONS if args.local or not args.all else list(AUTOMATIONS))
    results = run_automations(names)
    by_name = {result.name: result for result in results}

    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if args.github:
        issues = github_issues_with_comments(args.repo, token)
        by_name["assignment_request_watcher"] = check_assignment_request_watcher(issues)
        by_name["beginner_issue_supply_keeper"] = check_beginner_issue_supply(issues)
    if args.deployment:
        by_name["deployment_version_sentinel"] = check_deployment_version_sentinel(
            _deployment_versions(args.repo, token)
        )
    if args.model_watch:
        baseline_path = ROOT / "automation" / "model_watch.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
        by_name["model_deprecation_pricing_watcher"] = check_model_deprecation_pricing_watcher(
            baseline=baseline,
            current=_provider_models(),
        )

    ordered = [by_name[name] for name in names if name in by_name]
    for name, result in by_name.items():
        if result not in ordered:
            ordered.append(result)
    report = {
        "passed": all(result.passed for result in ordered),
        "count": len(ordered),
        "results": [result.to_dict() for result in ordered],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for result in ordered:
        print(f"{'PASS' if result.passed else 'FAIL'} {result.name}: {result.summary}")
    print(f"Report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
