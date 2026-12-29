"""Pure rules shared by the triage and pull request size workflows.

The workflows check out only the base branch and run this file from there,
so untrusted pull request code is never executed. Keeping the rules here
also lets the unit tests cover them without any GitHub access.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

SIZE_LABELS = ("size/XS", "size/S", "size/M", "size/L", "size/XL")

# Keyword rules use labels that already exist in the repository, matching
# the path labels in .github/labeler.yml and the issue templates.
TRIAGE_RULES = (
    ("security", ("security", "vulnerability", "xss", "injection", "secret", "token leak")),
    ("github_actions", ("github actions", "workflow", "ci failure", "codeql")),
    ("documentation", ("documentation", "readme", "docs", "typo")),
    ("dependencies", ("dependency", "dependencies", "dependabot", "pip audit")),
    ("testing", ("test", "coverage", "pytest", "flaky")),
    ("python", ("python", "traceback", "exception", "streamlit", "fastapi")),
)


def size_label(additions: int, deletions: int) -> str:
    """Return the size label for a pull request diff."""
    if additions < 0 or deletions < 0:
        raise ValueError("additions and deletions must not be negative")
    changed = additions + deletions
    if changed < 10:
        return "size/XS"
    if changed < 50:
        return "size/S"
    if changed < 200:
        return "size/M"
    if changed < 500:
        return "size/L"
    return "size/XL"


def triage_labels(title: str, body: str = "") -> list[str]:
    """Return existing repository labels suggested by issue text."""
    text = f"{title}\n{body}".lower()
    labels = []
    for label, keywords in TRIAGE_RULES:
        if any(re.search(rf"\b{re.escape(keyword)}\b", text) for keyword in keywords):
            labels.append(label)
    return labels


def title_tokens(title: str) -> set[str]:
    """Return meaningful lowercase tokens from an issue title."""
    stop = {"the", "a", "an", "and", "or", "to", "of", "in", "for", "with", "bug", "feature"}
    return {token for token in re.findall(r"[a-z0-9]+", title.lower()) if token not in stop and len(token) > 2}


def duplicate_score(first_title: str, second_title: str) -> float:
    """Return Jaccard similarity between two issue titles."""
    first = title_tokens(first_title)
    second = title_tokens(second_title)
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    size_parser = subparsers.add_parser("size")
    size_parser.add_argument("--additions", type=int, required=True)
    size_parser.add_argument("--deletions", type=int, required=True)

    triage_parser = subparsers.add_parser("triage")
    triage_parser.add_argument("--title", required=True)
    triage_parser.add_argument("--body", default="")

    args = parser.parse_args(argv)
    if args.command == "size":
        print(json.dumps({"label": size_label(args.additions, args.deletions), "all": list(SIZE_LABELS)}))
    else:
        print(json.dumps({"labels": triage_labels(args.title, args.body)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
