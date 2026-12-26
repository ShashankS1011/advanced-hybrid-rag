"""Tests for the thirty practical improvements."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "src" / "improvement_suite.py"
_SPEC = importlib.util.spec_from_file_location("improvement_suite", _PATH)
suite = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(suite)


def test_catalogue_lists_thirty_improvements():
    assert len(suite.IMPROVEMENTS) == 30
    assert len(set(suite.IMPROVEMENTS)) == 30


def test_adaptive_fusion_rewards_trusted_rankers():
    rankings = {"dense": ["a", "b"], "sparse": ["b", "a"]}
    plain = suite.adaptive_fusion(rankings)
    boosted = suite.adaptive_fusion(
        rankings, feedback={"dense": 1.0, "sparse": 0.0}
    )
    assert plain[0][1] == pytest.approx(plain[1][1])
    assert boosted[0][0] == "a"


def test_late_interaction_maxsim():
    query = [[1.0, 0.0], [0.0, 1.0]]
    assert suite.late_interaction_score(query, query) == pytest.approx(1.0)
    ranked = suite.rank_late_interaction(
        query, {"far": [[0.0, 0.0]], "near": query}
    )
    assert ranked[0][0] == "near"


def test_time_and_version_retrieval():
    items = [
        {"document_id": "d", "version": "1", "valid_to": "2026-01-01"},
        {
            "document_id": "d",
            "version": "2",
            "valid_from": "2026-01-01",
        },
    ]
    kept = suite.filter_by_time_and_version(items, as_of="2026-06-01")
    assert [item["version"] for item in kept] == ["2"]
    assert suite.latest_version(items)[0]["version"] == "2"
    pinned = suite.filter_by_time_and_version(items, version="1")
    assert len(pinned) == 1


def test_live_sync_and_deletion():
    plan = suite.plan_live_sync(
        {"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "9", "d": "4"}
    )
    assert plan["added"] == ["d"]
    assert plan["updated"] == ["b"]
    assert plan["deleted"] == ["c"]
    chunks = [{"document_id": "c"}, {"document_id": "a"}]
    assert suite.apply_deletions(chunks, plan["deleted"]) == [chunks[1]]


def test_tables_and_figures():
    text = (
        "| City | Rain |\n| --- | --- |\n| Pune | 12 |\n\n"
        "![chart](rain.png)\nFigure 1 Rainfall by city\n"
    )
    found = suite.extract_tables_and_figures(text)
    assert found["tables"][0][1] == ["Pune", "12"]
    assert found["figures"][0]["source"] == "rain.png"
    assert "City is Pune" in suite.table_to_text(found["tables"][0])


def test_canonical_duplicates():
    docs = [
        {"id": "a", "text": "the quick brown fox jumps"},
        {"id": "b", "text": "The quick brown fox jumps!"},
        {"id": "c", "text": "entirely different words here"},
    ]
    result = suite.canonical_duplicates(docs)
    assert result["canonical"]["b"] == "a"
    assert result["canonical"]["c"] == "c"


def test_claim_citation_repair():
    sources = [{"id": "s1", "text": "rain fell over Pune in June"}]
    claims = [
        {"text": "rain fell over Pune", "citations": ["missing"]},
        {"text": "stocks rose sharply today", "citations": []},
    ]
    repaired = suite.repair_claim_citations(claims, sources)
    assert repaired[0]["citations"] == ["s1"]
    assert repaired[0]["supported"] is True
    assert repaired[1]["supported"] is False


def test_contradictions():
    statements = [
        {"subject": "price", "value": "10", "source": "a"},
        {"subject": "Price", "value": "12", "source": "b"},
        {"subject": "colour", "value": "red", "source": "a"},
    ]
    conflicts = suite.find_contradictions(statements)
    assert [item["subject"] for item in conflicts] == ["price"]
    assert suite.has_negation_conflict(
        "the door is open today", "the door is not open today"
    )


def test_structured_answers_and_evidence_comparison():
    payload = suite.structured_answer(
        "Rain fell.", [{"source_id": "s1", "quote": "rain"}], confidence=0.8
    )
    assert suite.validate_structured_answer(payload) == []
    with pytest.raises(ValueError):
        suite.structured_answer(" ", [])
    compared = suite.compare_evidence(
        [{"source_id": "a"}, {"source_id": "b"}],
        [{"source_id": "b"}, {"source_id": "c"}],
    )
    assert compared["shared"] == ["b"]
    assert compared["agreement"] == pytest.approx(1 / 3, abs=0.001)


def test_collections_and_shared_views():
    view = suite.SharedView.create("col", "secret", ttl_seconds=60)
    assert view.allows("secret")
    assert not view.allows("wrong")
    assert not view.allows("secret", permission="edit")
    docs = [
        {"id": "1", "collection_id": "col", "text": "rain in Pune"},
        {"id": "2", "collection_id": "other", "text": "rain"},
    ]
    assert [d["id"] for d in suite.collection_view(docs, "col", "Pune")] == ["1"]


def test_conversation_branching():
    tree = suite.ConversationTree()
    root = tree.add("hello")
    first = tree.add("about rain", parent_id=root)
    branch = tree.branch(root, "about snow")
    assert tree.path(first) == ["hello", "about rain"]
    assert tree.path(branch) == ["hello", "about snow"]


def test_openai_compatible_endpoint():
    payload = {
        "model": "hybrid-rag",
        "messages": [{"role": "user", "content": "Will it rain?"}],
    }
    response = suite.handle_openai_chat_request(
        payload, lambda question: {"answer": "Yes.", "citations": ["s1"]}
    )
    assert response["object"] == "chat.completion"
    assert response["choices"][0]["message"]["content"] == "Yes."
    assert response["citations"] == ["s1"]
    with pytest.raises(ValueError):
        suite.handle_openai_chat_request({"messages": []}, lambda q: "x")


def test_webhooks_are_signed():
    registry = suite.WebhookRegistry()
    registry.register("https://example.com/hook", ["indexed"], "shh")
    deliveries = suite.WebhookRegistry.deliveries(registry, "indexed", {"id": 1})
    assert len(deliveries) == 1
    delivery = deliveries[0]
    assert suite.verify_webhook(
        "shh", delivery["body"], delivery["headers"]["X-Signature"]
    )
    assert registry.deliveries("other", {}) == []
    with pytest.raises(ValueError):
        registry.register("http://example.com", ["x"], "shh")


def test_batch_cost_preview():
    preview = suite.estimate_batch_cost(
        ["x" * 4000, {"text": "y" * 4000}],
        price_per_thousand=2.0,
        budget=1.0,
    )
    assert preview["tokens"] == 2000
    assert preview["estimated_cost"] == pytest.approx(4.0)
    assert preview["within_budget"] is False


def test_chunk_access_control():
    chunks = [
        {"id": "pub"},
        {"id": "role", "access": {"roles": ["legal"]}},
        {"id": "own", "access": {"owner": "u1"}},
        {"id": "hidden", "access": {"roles": ["finance"]}},
    ]
    kept = suite.filter_chunks_by_access(chunks, user_id="u1", roles=["legal"])
    assert [chunk["id"] for chunk in kept] == ["pub", "role", "own"]


def test_sensitive_quarantine_and_redaction():
    chunks = [
        {"id": "ok", "text": "rain in June"},
        {"id": "bad", "text": "mail me at person@example.com"},
    ]
    result = suite.quarantine_sensitive(chunks)
    assert [c["id"] for c in result["clean"]] == ["ok"]
    assert result["quarantined"][0]["quarantine_reasons"] == ["email"]
    assert "example.com" not in suite.redact_sensitive(chunks[1]["text"])


def test_audit_trail_chain():
    trail = suite.AuditTrail()
    trail.record("u1", "indexed", {"document": "d1"})
    trail.record("u1", "deleted", {"document": "d1"})
    assert trail.verify()
    trail.entries[0]["action"] = "tampered"
    assert not trail.verify()


def test_paraphrase_tests():
    variants = suite.paraphrase_variants("How do I find the cost?")
    assert len(variants) >= 3
    same = suite.paraphrase_consistency(["rain fell", "rain fell"])
    assert same == 1.0


def test_scale_and_load_tests():
    probe = suite.run_load_probe(lambda value: value * 2, [1, 2, 3])
    assert probe["requests"] == 3
    assert probe["failures"] == 0
    failing = suite.run_load_probe(
        lambda value: 1 / 0, [1]
    )
    assert failing["failures"] == 1
    plan = suite.scale_plan(500000)
    assert plan["shards"] == 2
    assert plan["vector_memory_mb"] > 0


def test_provider_drills():
    providers = [("first", lambda: True), ("second", lambda: True)]
    drill = suite.provider_drill(providers, down={"first"})
    assert drill["selected"] == "second"
    assert drill["recovered"] is True
    outage = suite.provider_drill(providers, down={"first", "second"})
    assert outage["recovered"] is False


def test_zero_downtime_index_switch():
    switch = suite.IndexSwitch(active="index_v1")
    switch.stage("index_v2")
    with pytest.raises(ValueError):
        switch.switch(lambda name: False)
    assert switch.switch(lambda name: True) == "index_v2"
    assert switch.rollback() == "index_v1"


def test_helm_cloud_and_air_gapped_bundle():
    values = suite.helm_values("example/app", replicas=3)
    assert "replicaCount: 3" in values
    assert "maxReplicas: 9" in values
    assert len(suite.cloud_checklist()) == 5
    files = {"app.py": "print(1)", "notes.txt": "offline"}
    manifest = suite.air_gapped_manifest(files, images=["app:1"])
    assert manifest["requires_network"] is False
    assert suite.verify_air_gapped_manifest(manifest, files)
    assert not suite.verify_air_gapped_manifest(manifest, {"app.py": "x"})


def test_migration_cookbook_and_architecture_record():
    guide = suite.migration_guide(
        "1.0",
        "2.0",
        [{"title": "new index", "action": "Rebuild the index.",
          "breaking": True}],
    )
    assert guide["breaking_changes"] == ["new index"]
    assert len(guide["steps"]) == 4
    book = suite.domain_cookbook("legal")
    assert book["chunk_size"] == 900
    with pytest.raises(ValueError):
        suite.domain_cookbook("unknown")
    record = suite.architecture_record(
        1, "Use hybrid search", "Dense alone misses names.",
        "Fuse both rankers.", "Ranking gets a little more complex.",
    )
    assert record.startswith("# 1. Use hybrid search")


def test_plugin_registry():
    registry = suite.PluginRegistry()
    registry.register("upper", "1.0", {"clean": str.upper})
    registry.register("bang", "1.0", {"clean": lambda text: text + "!"})
    assert registry.run_hook("clean", "rain") == "RAIN!"
    registry.set_enabled("bang", False)
    assert registry.run_hook("clean", "rain") == "RAIN"
    assert [p["name"] for p in registry.catalogue()] == ["bang", "upper"]


def test_benchmark_leaderboard():
    results = [
        {"name": "slow", "score": 0.9, "latency_ms": 900},
        {"name": "fast", "score": 0.9, "latency_ms": 100},
        {"name": "weak", "score": 0.5, "latency_ms": 10},
    ]
    ranked = suite.benchmark_leaderboard(results)
    assert [item["name"] for item in ranked] == ["fast", "slow", "weak"]
    assert "| 1 | fast |" in suite.leaderboard_markdown(results)


def test_contributor_ladder_and_mentorship():
    assert suite.contributor_ladder(0)["level"] == "newcomer"
    assert suite.contributor_ladder(6)["level"] == "regular"
    assert suite.contributor_ladder(50)["next_level"] is None
    mentors = [
        {"name": "Asha", "areas": ["search"], "capacity": 1},
        {"name": "Ravi", "areas": ["search"], "capacity": 3},
        {"name": "Mina", "areas": ["docs"], "capacity": 5},
    ]
    assert suite.match_mentor("search", mentors)["name"] == "Ravi"
    assert suite.match_mentor("security", mentors) is None
