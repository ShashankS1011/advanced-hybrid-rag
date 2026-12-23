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

## Branch ruleset still needed

Workflows cannot create a branch ruleset. Add it once in repository Settings
under Rules, then Rulesets, targeting the default branch:

1. Require a pull request before merging.
2. Require status checks: CI test jobs, Lint, CodeQL, Secret Scan.
3. Require branches to be up to date before merging.
4. Block force pushes and branch deletion.
5. Allow the owner bypass only for urgent fixes.
