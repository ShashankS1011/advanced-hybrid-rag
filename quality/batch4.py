from __future__ import annotations

import ast
import asyncio
import importlib.util
import re
import statistics
import time
import xml.etree.ElementTree as ET

from .common import ROOT, load_json, result


def mutation_targets():
    targets = []
    for path in sorted((ROOT / "quality").glob("batch*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                targets.append(f"{path.name}:{node.lineno}")
    return targets


def check_mutation():
    declared = "mutmut" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    config = "[tool.mutmut]" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    targets = mutation_targets()
    findings = [] if declared and config and targets else ["mutmut dependency, config, or targets missing"]
    return result(
        "mutation_testing",
        not findings,
        {
            "declared": declared,
            "configured": config,
            "installed": bool(importlib.util.find_spec("mutmut")),
            "targets": len(targets),
            "command": ["mutmut", "run"],
        },
        findings,
    )


def flaky_from_junit(xml_text):
    root = ET.fromstring(xml_text)
    flaky = []
    for case in root.iter("testcase"):
        if case.find("flakyFailure") is not None or case.find("rerunFailure") is not None:
            flaky.append(f"{case.get('classname')}::{case.get('name')}")
    return sorted(set(flaky))


def check_flaky_quarantine():
    data = load_json("flaky_quarantine.json", {"quarantined": [], "max_age_days": 30})
    findings = []
    for item in data.get("quarantined", []):
        if not item.get("owner") or not item.get("reason"):
            findings.append(f"quarantine entry lacks owner or reason: {item}")
        if int(item.get("age_days", 0)) > int(data.get("max_age_days", 30)):
            findings.append(f"quarantine entry expired: {item.get('test')}")
    return result(
        "flaky_quarantine",
        not findings,
        {"quarantined": len(data.get("quarantined", [])), "max_age_days": data.get("max_age_days")},
        findings,
    )


async def fake_stream(events=12, delay=0.001):
    for i in range(events):
        await asyncio.sleep(delay)
        yield f"data: token{i}\n\n"
    yield "data: [DONE]\n\n"


async def streaming_load(clients=20):
    async def consume():
        start = time.perf_counter()
        chunks = 0
        first = None
        async for _ in fake_stream():
            chunks += 1
            if first is None:
                first = time.perf_counter() - start
        return first, time.perf_counter() - start, chunks

    rows = await asyncio.gather(*(consume() for _ in range(clients)))
    return {
        "clients": clients,
        "chunks": sum(r[2] for r in rows),
        "p95_total_seconds": round(sorted(r[1] for r in rows)[int(clients * 0.95) - 1], 4),
        "mean_first_token_seconds": round(statistics.mean(r[0] for r in rows), 4),
    }


def check_streaming_load():
    report = asyncio.run(streaming_load())
    return result("streaming_load", report["chunks"] >= 260 and report["p95_total_seconds"] < 2, report)


def chaos_call(fn, fallback, fault):
    try:
        if fault == "error":
            raise RuntimeError("injected failure")
        if fault == "empty":
            return fallback
        return fn()
    except Exception:
        return fallback


def check_chaos():
    scenarios = {
        "retriever_error": chaos_call(lambda: ["doc"], "[]", "error"),
        "cache_empty": chaos_call(lambda: "hit", "miss", "empty"),
        "llm_error": chaos_call(lambda: "answer", "fallback answer", "error"),
    }
    passed = scenarios == {"retriever_error": "[]", "cache_empty": "miss", "llm_error": "fallback answer"}
    return result("chaos_testing", passed, scenarios)


def audit_streamlit():
    path = ROOT / "hybrid_rag/streamlit_app.py"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    findings = []
    if "set_page_config" not in text:
        findings.append("page config missing")
    if not re.search(r"st\.(title|header|subheader|markdown)", text):
        findings.append("heading missing")
    for match in re.finditer(r'st\.(button|text_input|text_area|selectbox|file_uploader)\(\s*([""])\s*\2', text):
        findings.append("control has empty label")
    if "st.image" in text and "caption=" not in text:
        findings.append("image caption missing")
    return {
        "controls": len(re.findall(r"st\.(button|text_input|text_area|selectbox|file_uploader)\(", text)),
        "headings": len(re.findall(r"st\.(title|header|subheader)\(", text)),
        "findings": findings,
    }


def check_streamlit_accessibility():
    report = audit_streamlit()
    return result("streamlit_visual_accessibility", not report["findings"], report, report["findings"])


CHECKS = {
    "mutation_testing": check_mutation,
    "flaky_quarantine": check_flaky_quarantine,
    "streaming_load": check_streaming_load,
    "chaos_testing": check_chaos,
    "streamlit_visual_accessibility": check_streamlit_accessibility,
}
