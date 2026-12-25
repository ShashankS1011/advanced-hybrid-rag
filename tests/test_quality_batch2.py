from quality.batch2 import CHECKS, audit_cache, estimate_tokens, rank, score_canary


def test_rank():
    assert rank("vector search", [{"id": "a", "text": "vector search"}, {"id": "b", "text": "cooking"}])[0] == "a"


def test_cache_collision():
    assert audit_cache(
        [
            {"id": "1", "query": "same question here", "answer": "a", "namespace": "d", "ttl_seconds": 1},
            {"id": "2", "query": "same question here", "answer": "b", "namespace": "d", "ttl_seconds": 1},
        ]
    )["findings"]


def test_tokens():
    assert estimate_tokens("12345678") == 2


def test_canary():
    assert (
        score_canary(
            {"answers": {"p": "yes"}}, {"probes": [{"id": "p", "must_include": ["yes"]}], "answers": {"p": "yes"}}
        )["candidate"]
        == 1
    )


def test_batch2_checks():
    results = {k: v() for k, v in CHECKS.items()}
    assert all(x["passed"] for x in results.values()), results
