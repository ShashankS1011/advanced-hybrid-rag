from __future__ import annotations

import ast
import re
from importlib import metadata

from .common import ROOT, load_json, result


def type_metrics():
    functions = annotated = any_count = 0
    for base in ("src", "hybrid_rag", "quality"):
        for path in (ROOT / base).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            any_count += sum(isinstance(n, ast.Name) and n.id == "Any" for n in ast.walk(tree))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions += 1
                    annotated += bool(node.returns or any(arg.annotation for arg in node.args.args))
    return {
        "functions": functions,
        "annotated_functions": annotated,
        "unannotated_functions": functions - annotated,
        "any_uses": any_count,
    }


def check_type_ratchet():
    baseline = load_json("type_baseline.json", {})
    metrics = type_metrics()
    findings = []
    if metrics["unannotated_functions"] > int(baseline.get("max_unannotated_functions", 10**9)):
        findings.append("unannotated function count increased")
    if metrics["any_uses"] > int(baseline.get("max_any_uses", 10**9)):
        findings.append("Any usage increased")
    return result("type_ratchet", not findings, {**metrics, "baseline": baseline}, findings)


FORBIDDEN = {
    ("src.security", "src.api"),
    ("src.config", "src.api"),
    ("hybrid_rag.streamlit_app", "src.api"),
    ("quality.batch1", "src.api"),
}


def import_edges():
    edges = []
    for base in ("src", "hybrid_rag", "quality"):
        for path in (ROOT / base).rglob("*.py"):
            module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    edges.append((module, node.module))
                if isinstance(node, ast.Import):
                    edges.extend((module, alias.name) for alias in node.names)
    return edges


def check_import_rules():
    violations = [f"{a} imports {b}" for a, b in import_edges() if (a, b) in FORBIDDEN]
    cycles = [f"{a} imports itself" for a, b in import_edges() if a == b]
    findings = violations + cycles
    return result("import_rules", not findings, {"edges": len(import_edges()), "violations": findings}, findings)


def config_env_vars():
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "src").glob("*.py"))
    env_names = set(
        re.findall(r"(?:os\.getenv|os\.environ\.get|environ\.get)\(\s*[\"']([A-Z][A-Z0-9_]{2,})[\"']", text)
    )
    env_names.update(re.findall(r"os\.environ\[\s*[\"']([A-Z][A-Z0-9_]{2,})[\"']\s*\]", text))
    return sorted(env_names)


def check_config_docs():
    docs = ""
    for name in ("README.md", ".env.example", "docs/configuration.md"):
        path = ROOT / name
        if path.exists():
            docs += path.read_text(encoding="utf-8", errors="ignore")
    important = [
        v
        for v in config_env_vars()
        if any(k in v for k in ("API_KEY", "MODEL", "URL", "TOKEN", "SECRET", "CHROMA", "GROQ"))
    ]
    missing = [v for v in important if v not in docs]
    return result("config_docs_drift", not missing, {"documented_checked": len(important), "missing": missing}, missing)


def audit_workflows():
    findings = []
    files = sorted((ROOT / ".github/workflows").glob("*.y*ml"))
    for path in files:
        text = path.read_text(encoding="utf-8")
        if "permissions:" not in text:
            findings.append(f"{path.name} has no permissions block")
        if "timeout-minutes:" not in text:
            findings.append(f"{path.name} has no timeout")
        for action in re.findall(r"uses:\s*([^\s]+)", text):
            if "@" in action and not re.search(r"@(v\d+(\.\d+)*|[0-9a-f]{40})$", action):
                findings.append(f"{path.name} uses unpinned action {action}")
    return {"workflows": len(files), "findings": findings}


def check_workflow_audit():
    report = audit_workflows()
    return result("workflow_audit", not report["findings"], report, report["findings"])


ALLOWED_LICENSES = ("MIT", "Apache", "BSD", "ISC", "PSF", "Python Software Foundation", "MPL", "LGPL", "GPL")


def license_inventory():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    names = sorted(set(re.findall(r'"([A-Za-z0-9_.-]+)(?:>=|==|~=|\[)', text)))
    rows = []
    for name in names:
        try:
            meta = metadata.metadata(name)
            lic = meta.get("License") or ""
            classifiers = ";".join(c for c in (meta.get_all("Classifier") or []) if c.startswith("License"))
            rows.append(
                {"name": name, "version": metadata.version(name), "license": lic or classifiers, "installed": True}
            )
        except metadata.PackageNotFoundError:
            rows.append({"name": name, "version": None, "license": "not installed", "installed": False})
    return rows


def check_license_provenance():
    rows = license_inventory()
    findings = []
    for row in rows:
        if row["installed"] and row["license"] and not any(x in row["license"] for x in ALLOWED_LICENSES):
            findings.append(f"{row['name']} license needs review: {row['license'][:80]}")
    return result(
        "license_provenance",
        not findings,
        {"packages": len(rows), "installed": sum(r["installed"] for r in rows), "inventory": rows},
        findings,
    )


CHECKS = {
    "type_ratchet": check_type_ratchet,
    "import_rules": check_import_rules,
    "config_docs_drift": check_config_docs,
    "workflow_audit": check_workflow_audit,
    "license_provenance": check_license_provenance,
}
