from quality.batch5 import CHECKS, audit_workflows, import_edges, type_metrics


def test_type_metrics():
    assert type_metrics()["functions"] > 20


def test_import_edges():
    assert import_edges()


def test_workflow_audit_shape():
    assert audit_workflows()["workflows"] >= 5


def test_batch5_checks():
    results = {k: v() for k, v in CHECKS.items()}
    assert all(x["passed"] for x in results.values()), results
