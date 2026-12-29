from quality.batch3 import CHECKS, diff_openapi, routes


def test_routes_present():
    assert len(routes()) >= 10


def test_openapi_diff_detects_removal():
    assert diff_openapi({"paths": {"/x": {"get": {}}}}, {"paths": {}})["breaking"]


def test_batch3_checks():
    results = {k: v() for k, v in CHECKS.items()}
    assert all(x["passed"] for x in results.values()), results
