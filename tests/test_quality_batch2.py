import math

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
    assert estimate_tokens("hello world") == math.ceil(len("hello world") / 4)


def test_tokens_emoji_and_cjk():
    emoji_only = "🚀🔥✅🎉"
    assert estimate_tokens(emoji_only) == max(1, math.ceil(len(emoji_only) / 4))
    assert estimate_tokens(emoji_only) >= 1

    cjk_samples = [
        "東京の天気は晴れです",
        "混合检索系统测试",
        "하이브리드 검색 테스트",
    ]
    for sample in cjk_samples:
        count = estimate_tokens(sample)
        assert isinstance(count, int)
        assert count > 0
        assert count == max(1, math.ceil(len(sample) / 4))

    mixed = "Hybrid RAG 混合検索 🚀 v1.6 ✅"
    mixed_count = estimate_tokens(mixed)
    assert mixed_count == max(1, math.ceil(len(mixed) / 4))
    assert mixed_count > estimate_tokens("Hybrid RAG")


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
