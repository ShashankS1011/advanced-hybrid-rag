from quality.batch1 import CHECKS, claim_groundedness, curate_golden, fuzz_ingestion, restore_drill


def test_groundedness_flags_unsupported_claim():
    report = claim_groundedness("Cats sleep all day [1].", ["Dogs bark at night."])
    assert report["score"] == 0


def test_golden_curation_flags_duplicates():
    row = {"id": "1", "question": "Same?", "expected_sources": ["a"], "language": "en", "category": "x"}
    assert curate_golden([row, dict(row)])["findings"]


def test_ingestion_fuzz_never_crashes():
    assert fuzz_ingestion(25)["crashes"] == []


def test_restore_drill_is_identical():
    assert restore_drill()["identical"]


def test_batch1_checks_pass():
    results = {name: check() for name, check in CHECKS.items()}
    assert all(item["passed"] for item in results.values()), results
