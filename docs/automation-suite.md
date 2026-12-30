# Automation Suite

The automation suite protects the public demo, release surfaces, contributor flow, and retrieval quality. Every automation writes a JSON report. Browser, GitHub, and provider automations are read only by default. They do not post comments, create issues, or open pull requests unless a workflow input explicitly enables that action.

## The 20 automations

1. Live journey visual recorder. Records desktop and mobile starter questions, abstention, export state, clear chat, and undo with Playwright screenshots and optional video.
2. Deployment version sentinel. Compares repository, live app, GitHub release, PyPI, container, and docs versions.
3. Provider credential health sentinel. Classifies invalid credentials, missing models, rate limits, and provider outages without exposing secrets.
4. Sample corpus contract guardian. Verifies every bundled sample loads and chunks, starter questions are supported, and an unanswerable question abstains.
5. Retrieval trace differ. Stores BM25, lexical, and fused ranks for golden questions and reports rank movement.
6. PDF highlight coverage meter. Measures how many citation phrases produce exact visible PDF highlights.
7. Citation destination checker. Opens cited PDF pages and verifies page bounds and rendered images.
8. Upload polyglot and MIME spoofing simulator. Tests disguised scripts and macros inside supported upload formats.
9. Runtime secret leakage canary. Checks synthetic secrets against errors, retrieved context, answers, telemetry, and exports.
10. Streamlit state property tester. Randomizes workspace switching, clear chat, undo, export, mode, and threshold actions while checking invariants.
11. Keyboard accessibility journey. Verifies tab order, visible focus, labels, and contrast through browser interaction.
12. Cross surface parity checker. Verifies SDK, CLI, API, MCP, and Streamlit share the evidence and abstention contract.
13. Cache differential verifier. Compares cached and fresh answers across document update and deletion scopes.
14. Index corruption recovery drill. Damages a disposable chunk cache and verifies safe rejection and rebuild.
15. Release asset verifier. Downloads release assets, verifies wheel, source archive, SBOM, checksums, and clean installation across Python versions.
16. Demo media refresher. Regenerates README screenshots from the live journey and stores them as workflow artifacts for review.
17. Assignment request watcher. Flags proper contributor assignment requests waiting beyond 24 hours.
18. Beginner issue supply keeper. Tracks open unassigned beginner issues by area against a floor.
19. Model deprecation and pricing watcher. Watches configured provider models for removal, context changes, and pricing changes.
20. Shadow retrieval tuner. Tests retrieval weights offline against golden questions and reports whether a guardrail passed before any change is proposed.

## Commands

```bash
python scripts/run_automations.py --list
python scripts/run_automations.py --local
python scripts/run_automations.py --all --github --deployment --model-watch
python scripts/live_journey.py --record-video
```

## Workflows

- Automation Suite runs deterministic local checks on relevant pushes, pull requests, and weekly.
- Live Demo Automation records the hosted journey, keyboard accessibility, deployment versions, provider health, and fresh screenshots weekly.
- Contributor Operations reports waiting assignment requests, beginner issue supply, and model changes weekly.
- Shadow Retrieval Tuner runs offline tuning weekly and uploads the report.
- Release Asset Verifier runs when a release is published and can also be started manually for a tag.

## Safety defaults

- No automation uploads user files to the live demo.
- No automation enters credentials into the browser.
- Provider checks use repository secrets only inside GitHub Actions and never print secret values.
- Contributor automations report only. A maintainer still decides assignment and issue creation.
- Shadow tuning reports only unless a maintainer explicitly enables a proposal workflow.
