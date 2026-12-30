# Automation

## What runs on its own

| Automation | Trigger | Purpose |
| --- | --- | --- |
| Issue Type | Issue opened or labelled | Sets Bug, Feature or Task from title and labels |
| Streamlit Health | Daily and on app changes | Checks the deployed app health endpoint |
| Secret Scan | Push, pull request, weekly | Blocks leaked keys with gitleaks |
| Container Scan | Docker changes and weekly | Blocks fixable high and critical image flaws |
| Version check | Lint workflow | Keeps version equal in package, citation, app and tag |
| Coverage gate | CI | Fails below the coverage floor and comments on pull requests |
| Dependabot groups | Weekly | Batches minor and patch updates into fewer pull requests |
| Release assets | Version tag | Publishes wheel, source archive, SBOM, checksums and provenance |
| Scheduled Evaluation Report | Weekly | Runs the deterministic retrieval comparison, summarises it, and fails below the recall floor |
| Embedding Drift Check | Weekly and on retriever changes | Probes the configured embedding model so related text stays closer than unrelated text |
| Issue Triage | Issue opened | Suggests existing labels from issue text and flags possible duplicates, skipping the owner and bots |
| Pull Request Size Labels | Pull request opened or updated | Applies one size label from the diff size, using base branch code only |
| Dependency Security Audit | Weekly and on requirement changes | Audits Python dependencies for known vulnerabilities |
| Release Drafter | Push to main | Keeps the next release notes draft current |
| Documentation Link Checker | Weekly and on doc changes | Checks Markdown and documentation links |
| Stale Issue Reminder | Weekly | Marks inactive unassigned issues stale and comments once, never closes anything |
| Stale Assigned Issue Follow-Up | Weekly | Nudges inactive assignees and releases stale assignments |
| Workflow Failure Issues | Scheduled workflow failure | Opens or updates one tracking issue per failing scheduled workflow |
| Automation Suite | Relevant push, pull request, weekly | Runs corpus, retrieval trace, citation, upload safety, secret canary, state, parity, cache, corruption, release asset, and shadow tuner checks |
| Live Demo Automation | Weekly and manual | Records desktop and mobile journeys, keyboard accessibility, deployment versions, provider health, and fresh screenshots |
| Contributor Operations | Weekly and manual | Reports waiting assignment requests, beginner issue supply, and provider model changes |
| Shadow Retrieval Tuner | Weekly and manual | Tunes retrieval weights offline and uploads a guardrail report |
| Release Asset Verifier | Release published and manual | Verifies release assets and clean wheel installation across Python versions |

## Notes

* Pull request size labels run from the base branch only. Pull request code
  is never checked out in that workflow, which keeps it safe for forks.
* The scheduled evaluation report uses the deterministic comparison, so it
  needs no API key.
* The embedding drift check can pin an expected centroid. Generate one with
  `python scripts/check_embedding_drift.py --write-baseline baseline.json`
  and pass `--baseline baseline.json` to compare against it.
* Size and stale labels are created by their workflows when missing.

## Branch ruleset still needed

Workflows cannot create a branch ruleset. Add it once in repository Settings
under Rules, then Rulesets, targeting the default branch:

1. Require a pull request before merging.
2. Require status checks: CI test jobs, Lint, CodeQL, Secret Scan.
3. Require branches to be up to date before merging.
4. Block force pushes and branch deletion.
5. Allow the owner bypass only for urgent fixes.

See [Automation Suite](automation-suite.md) for all 20 automations, commands, and safety defaults.
