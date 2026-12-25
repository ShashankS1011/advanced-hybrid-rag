# Quality Program

This program turns broad quality ideas into small checks that run locally and in automation. Each check returns a clear pass or fail result with supporting metrics. The full run covers retrieval quality, safety, resilience, interface stability, and project hygiene.

Run every check with this command:

```bash
python3 -m quality.cli
```

Run one check by naming it after the command. Add the JSON flag when another tool needs structured evidence.

## Checks

1. Citation groundedness scores each answer claim against supplied source text and requires a citation marker.
2. Golden dataset curation validates required fields, duplicate questions, source expectations, language coverage, and category coverage.
3. Adversarial prompt fuzzing mutates known override attempts and measures how many pass the security guardrail.
4. Ingestion fuzzing feeds malformed bytes and odd text through safe parsing paths and records clean rejection.
5. Index restore drill backs up an index directory, deletes the original, restores the copy, and compares file hashes.
6. Upgrade test checks the declared Python range, installed package versions, and core module imports.
7. Multilingual benchmark measures recall across English, Spanish, French, and German style queries.
8. Semantic cache audit checks expiry values, namespaces, and near duplicate entries with conflicting answers.
9. Cost and token regression estimates prompt cost and compares each prompt with a stored budget.
10. Model canary compares candidate answers with baseline probe expectations and an approved model list.
11. OpenAPI diff builds a route snapshot and fails when a path or operation disappears.
12. Schemathesis readiness validates the stored schema and provides a repeatable command for a local API.
13. MCP snapshot compares exposed tool names with the stored expectation.
14. SDK drift compares public client methods with the stored expectation.
15. Hypothesis properties cover token handling, similarity bounds, token estimates, and groundedness bounds.
16. Mutation testing is configured for the quality package and runs in the deep automation job.
17. Flaky quarantine requires an owner, a reason, and an expiry limit for every quarantined test.
18. Streaming load runs concurrent local streams and records first token timing plus total timing.
19. Chaos testing injects retriever, cache, and model failures and verifies calm fallback behavior.
20. Streamlit visual accessibility checks page setup, headings, control labels, and image captions.
21. Type ratchet prevents growth in unannotated functions and broad Any usage.
22. Import rules block selected layer violations and self imports.
23. Config docs drift checks important environment names against reader facing documentation.
24. Workflow audit checks permissions, timeouts, and pinned action versions.
25. License provenance inventories declared packages and flags installed licenses outside the approved list.

## Automation

The main automation job installs development tools, runs every gate with strict upgrade checks, runs the quality tests, and uploads evidence. A weekly deep job also exercises Schemathesis against a local API and starts a mutation sample. Manual runs can request the deep job when a change touches contracts or core logic.

## Updating Expectations

Update a stored expectation only when the new behavior is intentional. Review the diff with the same care as a public contract change. Keep golden data small, readable, and representative. Add a case when a real failure teaches a new lesson.
