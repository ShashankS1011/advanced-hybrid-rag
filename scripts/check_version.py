"""Fail when the project version disagrees across files or with the release tag."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATTERNS = {
    "pyproject.toml": r'^version\s*=\s*"([^"]+)"',
    "CITATION.cff": r'^version:\s*"([^"]+)"',
    "hybrid_rag/__init__.py": r'^__version__\s*=\s*"([^"]+)"',
    "hybrid_rag/streamlit_app.py": r"brand-subtitle\">v([0-9][^ <]*)",
}


def collect_versions(root: Path = ROOT) -> dict[str, str]:
    versions: dict[str, str] = {}
    for relative, pattern in PATTERNS.items():
        text = (root / relative).read_text(encoding="utf-8")
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match is None:
            raise SystemExit(f"Version not found in {relative}")
        versions[relative] = match.group(1)
    return versions


def main() -> int:
    versions = collect_versions()
    unique = set(versions.values())
    if len(unique) != 1:
        for path, version in sorted(versions.items()):
            print(f"{path}: {version}")
        print("Version mismatch across files.")
        return 1
    version = unique.pop()
    tag = os.environ.get("GITHUB_REF_NAME", "")
    if tag.startswith("v") and tag[1:] != version:
        print(f"Tag {tag} does not match project version {version}.")
        return 1
    print(f"Version {version} is consistent across {len(versions)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
