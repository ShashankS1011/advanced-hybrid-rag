from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation" / "quality"
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(text):
    return [t.casefold() for t in TOKEN.findall(str(text))]


def load_json(name, default=None):
    path = DATA / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def result(name, passed, metrics=None, findings=None):
    return {"check": name, "passed": bool(passed), "metrics": metrics or {}, "findings": findings or []}
