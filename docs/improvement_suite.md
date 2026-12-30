# Improvement suite

This page explains the thirty practical improvements that live in `src/improvement_suite.py`. Each one is a small building block with no new dependency. You can adopt a single piece without touching the rest of the pipeline, and every piece has a test in `tests/test_improvement_suite.py`.

## Retrieval quality

1. Adaptive fusion. `adaptive_fusion` blends ranked lists with reciprocal rank fusion and lets reader feedback shift the weight toward the ranker that has earned more trust.
2. Late interaction. `late_interaction_score` and `rank_late_interaction` score token vectors with MaxSim, so a rare name in the question can still find its match in a long document.
3. Time and version retrieval. `filter_by_time_and_version` keeps only the documents that were valid at the moment you ask about, and `latest_version` picks the newest copy of each document.
4. Live sync and deletion. `plan_live_sync` compares two maps of document hashes and names what was added, updated or deleted, while `apply_deletions` removes chunks whose source is gone.
5. Tables and figures. `extract_tables_and_figures` pulls tables, images and captions out of a document, and `table_to_text` turns a table into plain sentences that search can match.
6. Canonical duplicates. `canonical_duplicates` gathers exact and near copies behind one canonical document, so answers stop citing the same page five times.

## Answers people can trust

7. Claim citation repair. `repair_claim_citations` finds the source that best supports each claim, repairs broken citations and marks claims that nothing supports.
8. Contradictions. `find_contradictions` groups statements by subject and surfaces the ones that disagree, and `has_negation_conflict` catches a quiet not hiding in one of two similar sentences.
9. Structured answers. `structured_answer` returns one stable shape with a summary, evidence, caveats and confidence, and `validate_structured_answer` checks that shape before a client sees it.
10. Evidence comparison. `compare_evidence` shows which sources two answers share, which ones only one of them used and how much the two agree.

## Working together

11. Collections and shared views. `SharedView` creates an expiring link with a view, comment or edit permission, and `collection_view` ranks one collection for the person opening it.
12. Conversation branching. `ConversationTree` lets a reader branch from any earlier turn and follow either path without losing the original thread.
13. OpenAI compatible endpoint. `handle_openai_chat_request` accepts the familiar chat completions shape and returns citations alongside the answer, so existing clients keep working.
14. Webhooks. `WebhookRegistry` builds signed deliveries for events such as a finished index run, with a retry schedule the caller can follow.
15. Batch cost preview. `estimate_batch_cost` counts tokens and estimates spend before a batch job starts, so nobody meets the bill by surprise.

## Safety and control

16. Chunk access control. `filter_chunks_by_access` keeps only the chunks a reader may see, based on ownership, named users and roles.
17. Sensitive data quarantine. `quarantine_sensitive` holds back chunks that look like they carry contact details, card numbers or secrets, and names the reason for each hold.
18. Audit trail. `AuditTrail` records who did what in a hash chain that anyone can verify later, so quiet edits to history show up at once.

## Proof it works

19. Paraphrase tests. `paraphrase_variants` rewords a question in a few honest ways and `paraphrase_consistency` measures whether the answers still agree.
20. Scale and load tests. `run_load_probe` times a callable and reports the spread, and `scale_plan` estimates vector memory and shard count before you grow.
21. Provider drills. `provider_drill` walks the provider chain with some providers marked down, proving failover works before a real outage tests it.
22. Zero downtime index switch. `IndexSwitch` stages a new index, promotes it only after validation passes and rolls back in one step if readers complain.

## Running it anywhere

23. Helm and cloud deployment. `helm_values` renders the values a chart needs for a small cloud deploy, and `cloud_checklist` lists the habits that keep it healthy.
24. Air gapped bundle. `air_gapped_manifest` checksums every file in an offline bundle, and `verify_air_gapped_manifest` confirms the bundle arrived whole.
25. Migration guides. `migration_guide` turns a list of changes into ordered steps with the breaking changes called out at the top.
26. Domain cookbooks. `domain_cookbook` carries starting settings and answer guidance for legal, medical, finance, support and engineering collections.
27. Architecture records. `architecture_record` renders a decision with its context and consequences in one consistent shape that future readers can follow.

## Growing the project

28. Plugin registry. `PluginRegistry` lets extensions register hooks, switch themselves off and show up in one catalogue.
29. Benchmark leaderboard. `benchmark_leaderboard` ranks runs by quality first and then by speed and cost, and `leaderboard_markdown` prints the table for the docs.
30. Contributor ladder and mentorship. `contributor_ladder` names the next step for a contributor at any level, and `match_mentor` pairs a newcomer with a mentor who knows the area and has room.

## How to use it

Import the helpers you need and pass plain dictionaries and lists. Nothing here reaches the network or writes to disk, which keeps each piece easy to test and safe to try. Start with the one improvement your readers feel most, measure it, and then take the next.
