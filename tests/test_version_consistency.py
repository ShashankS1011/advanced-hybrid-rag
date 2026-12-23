import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_checker():
    spec = importlib.util.spec_from_file_location("check_version", ROOT / "scripts" / "check_version.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_version_matches_across_files():
    versions = load_checker().collect_versions(ROOT)
    assert len(set(versions.values())) == 1, versions
