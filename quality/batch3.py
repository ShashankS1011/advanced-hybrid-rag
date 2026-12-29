from __future__ import annotations

import ast
import importlib.util
import shutil

from .common import DATA, ROOT, load_json, result


def routes():
    tree = ast.parse((ROOT / "src/api.py").read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr in {"get", "post", "put", "patch", "delete"}
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                ):
                    found.append(
                        {"method": dec.func.attr.upper(), "path": str(dec.args[0].value), "handler": node.name}
                    )
    return sorted(found, key=lambda x: (x["path"], x["method"]))


def openapi_snapshot():
    paths = {}
    for route in routes():
        paths.setdefault(route["path"], {})[route["method"].lower()] = {
            "operationId": route["handler"],
            "responses": {"200": {"description": "OK"}},
        }
    return {"openapi": "3.1.0", "info": {"title": "Advanced Hybrid RAG", "version": "snapshot"}, "paths": paths}


def diff_openapi(old, new):
    findings = []
    for path, ops in old.get("paths", {}).items():
        if path not in new.get("paths", {}):
            findings.append(f"removed path {path}")
            continue
        for method in ops:
            if method not in new["paths"][path]:
                findings.append(f"removed operation {method.upper()} {path}")
    added = [p for p in new.get("paths", {}) if p not in old.get("paths", {})]
    return {"breaking": findings, "added_paths": added}


def check_openapi_diff():
    baseline = load_json("openapi_snapshot.json", {})
    report = diff_openapi(baseline, openapi_snapshot())
    return result("openapi_diff", not report["breaking"], {"routes": len(routes()), **report}, report["breaking"])


def schemathesis_command(schema="evaluation/quality/openapi_snapshot.json", base="http://127.0.0.1:8000"):
    return ["schemathesis", "run", schema, "--url", base, "--checks", "all", "--max-examples", "25"]


def check_schemathesis():
    installed = bool(shutil.which("schemathesis") or importlib.util.find_spec("schemathesis"))
    declared = "schemathesis" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    schema = DATA / "openapi_snapshot.json"
    findings = [] if declared and schema.exists() else ["schemathesis dependency or schema snapshot missing"]
    return result(
        "schemathesis",
        not findings,
        {"installed": installed, "declared": declared, "command": schemathesis_command()},
        findings,
    )


def mcp_tools():
    tree = ast.parse((ROOT / "hybrid_rag/mcp_server.py").read_text(encoding="utf-8"))
    return sorted(
        node.name.removeprefix("_tool_")
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("_tool_")
    )


def check_mcp_snapshot():
    expected = load_json("mcp_snapshot.json", [])
    actual = mcp_tools()
    findings = [] if actual == expected else [f"MCP tools drifted: expected {expected}, got {actual}"]
    return result("mcp_snapshot", not findings, {"tools": actual}, findings)


def sdk_methods():
    tree = ast.parse((ROOT / "hybrid_rag/client.py").read_text(encoding="utf-8"))
    methods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in {"HybridRAGClient", "AsyncHybridRAGClient"}:
            methods.update(
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_")
            )
    return sorted(methods)


def check_sdk_drift():
    expected = load_json("sdk_snapshot.json", [])
    actual = sdk_methods()
    findings = [] if actual == expected else [f"SDK methods drifted: expected {expected}, got {actual}"]
    return result("sdk_drift", not findings, {"methods": actual, "routes": len(routes())}, findings)


def check_hypothesis():
    declared = "hypothesis" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    tests = (ROOT / "tests/test_quality_hypothesis.py").exists()
    installed = bool(importlib.util.find_spec("hypothesis"))
    findings = [] if declared and tests else ["hypothesis dependency or property tests missing"]
    return result(
        "hypothesis", not findings, {"declared": declared, "installed": installed, "property_tests": tests}, findings
    )


CHECKS = {
    "openapi_diff": check_openapi_diff,
    "schemathesis": check_schemathesis,
    "mcp_snapshot": check_mcp_snapshot,
    "sdk_drift": check_sdk_drift,
    "hypothesis": check_hypothesis,
}


def check_mcp_snapshot():
    expected = load_json("mcp_snapshot.json", [])
    actual = mcp_tools()
    findings = [] if actual == expected else [f"MCP tools drifted: expected {expected}, got {actual}"]
    return result("mcp_snapshot", not findings, {"tools": actual}, findings)


def check_sdk_drift():
    expected = load_json("sdk_snapshot.json", [])
    actual = sdk_methods()
    findings = [] if actual == expected else [f"SDK methods drifted: expected {expected}, got {actual}"]
    return result("sdk_drift", not findings, {"methods": actual, "routes": len(routes())}, findings)


def check_hypothesis():
    declared = "hypothesis" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    tests = (ROOT / "tests/test_quality_hypothesis.py").exists()
    installed = bool(importlib.util.find_spec("hypothesis"))
    findings = [] if declared and tests else ["hypothesis dependency or property tests missing"]
    return result(
        "hypothesis", not findings, {"declared": declared, "installed": installed, "property_tests": tests}, findings
    )


CHECKS = {
    "openapi_diff": check_openapi_diff,
    "schemathesis": check_schemathesis,
    "mcp_snapshot": check_mcp_snapshot,
    "sdk_drift": check_sdk_drift,
    "hypothesis": check_hypothesis,
}
