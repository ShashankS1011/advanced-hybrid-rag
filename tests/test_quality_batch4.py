import asyncio

from quality.batch4 import CHECKS, chaos_call, flaky_from_junit, streaming_load


def test_flaky_parse():
    assert flaky_from_junit('<testsuite><testcase classname="a" name="b"><flakyFailure/></testcase></testsuite>') == [
        "a::b"
    ]


def test_chaos_fallback():
    assert chaos_call(lambda: 1, 2, "error") == 2


def test_streaming():
    assert asyncio.run(streaming_load(3))["chunks"] == 39


def test_batch4_checks():
    results = {k: v() for k, v in CHECKS.items()}
    assert all(x["passed"] for x in results.values()), results
