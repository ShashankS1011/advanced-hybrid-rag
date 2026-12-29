from __future__ import annotations

import importlib
import math
import os
import platform
import re
from collections import Counter
from importlib import metadata

from .common import ROOT, load_json, result, tokens


def check_upgrade():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'requires-python\s*=\s*"([^"]+)"', text)
    findings = []
    checked = 0
    for name in ("fastapi", "pydantic", "pytest", "streamlit"):
        try:
            metadata.version(name)
            checked += 1
        except metadata.PackageNotFoundError:
            findings.append(f"{name} is not installed")
    for module in ("src.security", "src.config", "src.prompts"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            findings.append(f"{module}: {exc}")
    strict = os.getenv("QUALITY_STRICT_UPGRADE") == "1"
    return result(
        "upgrade_test",
        not findings or not strict,
        {
            "python": platform.python_version(),
            "requires_python": match.group(1) if match else None,
            "packages_checked": checked,
        },
        findings,
    )


def rank(query, docs):
    q = set(tokens(query))
    scores = []
    for doc in docs:
        words = tokens(doc["text"])
        counts = Counter(words)
        score = sum((1 + math.log(counts[w])) for w in q if w in counts) / max(1, len(q))
        scores.append((score, doc["id"]))
    return [doc_id for score, doc_id in sorted(scores, reverse=True) if score > 0]


def check_multilingual():
    data = load_json("multilingual.json", {"docs": [], "queries": []})
    hits = 0
    by_lang = {}
    for query in data["queries"]:
        found = query["expected"] in rank(query["question"], data["docs"])[:3]
        hits += found
        by_lang[query["language"]] = by_lang.get(query["language"], 0) + found
    recall = hits / len(data["queries"]) if data["queries"] else 0
    return result(
        "multilingual_benchmark",
        recall >= 0.8,
        {"queries": len(data["queries"]), "recall_at_3": round(recall, 4), "hits_by_language": by_lang},
    )


def similarity(a, b):
    x, y = set(tokens(a)), set(tokens(b))
    return len(x & y) / len(x | y) if x or y else 1.0


def audit_cache(entries, threshold=0.82):
    findings = []
    pairs = 0
    for i, left in enumerate(entries):
        if left.get("ttl_seconds", 1) <= 0:
            findings.append(f"{left.get('id')} has invalid ttl")
        if not left.get("namespace"):
            findings.append(f"{left.get('id')} has no namespace")
        for right in entries[i + 1 :]:
            pairs += 1
            if (
                left.get("namespace") == right.get("namespace")
                and similarity(left["query"], right["query"]) >= threshold
                and left.get("answer") != right.get("answer")
            ):
                findings.append(f"near duplicate collision {left.get('id')} {right.get('id')}")
    return {"entries": len(entries), "pairs": pairs, "findings": findings}


def check_semantic_cache():
    entries = load_json("cache_entries.json", [])
    report = audit_cache(entries)
    live = "unavailable"
    try:
        from src.pipeline import QueryCache

        cache = QueryCache()
        live = type(cache).__name__
    except Exception as exc:
        live = f"unavailable: {exc}"
    return result("semantic_cache_audit", not report["findings"], {**report, "live_cache": live}, report["findings"])


def estimate_tokens(text):
    return max(1, math.ceil(len(str(text)) / 4))


def check_cost_token():
    baseline = load_json("cost_baseline.json", {})
    prompts = baseline.get("prompts", {})
    prices = baseline.get("price_per_million", {"input": 0.59, "output": 0.79})
    findings, total, cost = [], 0, 0.0
    for name, spec in prompts.items():
        count = estimate_tokens(spec["text"]) + int(spec.get("expected_output_tokens", 0))
        total += count
        cost += (
            estimate_tokens(spec["text"]) * prices["input"] / 1e6
            + int(spec.get("expected_output_tokens", 0)) * prices["output"] / 1e6
        )
        if count > int(spec["max_tokens"]):
            findings.append(f"{name} uses {count} tokens above budget {spec['max_tokens']}")
    if cost > float(baseline.get("max_cost_usd", 1)):
        findings.append("estimated cost above budget")
    return result(
        "cost_token_regression",
        not findings,
        {"prompts": len(prompts), "tokens": total, "estimated_cost_usd": round(cost, 6)},
        findings,
    )


def score_canary(candidate, baseline):
    probes = baseline.get("probes", [])
    scores = {}
    for label, answers in (("baseline", baseline.get("answers", {})), ("candidate", candidate.get("answers", {}))):
        hits = sum(
            all(term.casefold() in answers.get(p["id"], "").casefold() for term in p["must_include"]) for p in probes
        )
        scores[label] = hits / len(probes) if probes else 0
    return scores


def check_model_canary():
    data = load_json("model_canary.json", {})
    candidate = {
        "model": os.getenv("CANARY_MODEL", data.get("candidate", {}).get("model")),
        "answers": data.get("candidate", {}).get("answers", {}),
    }
    scores = score_canary(candidate, data.get("baseline", {}))
    allowed = set(data.get("allowed_models", []))
    findings = []
    if allowed and candidate["model"] not in allowed:
        findings.append("candidate model is not allowlisted")
    if scores["candidate"] < scores["baseline"] - 0.05:
        findings.append("candidate quality regressed")
    return result("model_canary", not findings, {"candidate_model": candidate["model"], **scores}, findings)


CHECKS = {
    "upgrade_test": check_upgrade,
    "multilingual_benchmark": check_multilingual,
    "semantic_cache_audit": check_semantic_cache,
    "cost_token_regression": check_cost_token,
    "model_canary": check_model_canary,
}
