# Contributing to Advanced Production Hybrid RAG Engine

Thank you for considering contributing to this open-source project. Contributions of bug fixes, feature enhancements, retrieval benchmarks, documentation improvements, and test coverage are all welcome.

New to the codebase? Read the [Start Here: Architecture Map & Contributor Roadmap](https://github.com/ShashankS1011/advanced-hybrid-rag/discussions/70) discussion thread and browse open [Good First Issues](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee+-linked%3Apr).

---

## Development Setup

1. Fork the repository and clone your fork locally:
   ```bash
   git clone https://github.com/<your-username>/advanced-hybrid-rag.git
   cd advanced-hybrid-rag
   ```

2. Create and activate a Python 3.11+ virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows PowerShell: .\venv\Scripts\Activate.ps1
   ```

3. Install runtime and development dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install ruff
   ```

4. Copy `.env.example` to `.env` and add your Groq API key (`GROQ_API_KEY`) for end-to-end manual testing (unit tests run offline with mocks).

---

## Safe Handling of API Keys

- **Where keys belong:** Store local credentials (`GROQ_API_KEY`, `LLM_API_KEY`, `API_AUTH_TOKEN`) only in your untracked `.env` file (copied from `.env.example`) or in shell environment variables. For offline local testing without an API key, set `LLM_PROVIDER=ollama`.
- **Where keys must never go:** Never paste real key values into Python source files, tests, notebooks, documentation, `.env.example`, or pull request descriptions. Always use placeholders such as `your_groq_api_key_here` in examples.
- **Confirm `.env` is ignored by Git:** Before staging or committing changes, verify that `.env` is excluded by `.gitignore`:
  ```bash
  git check-ignore -v .env
  git status --short
  ```
  `git check-ignore -v .env` should reference `.gitignore`, and `.env` should not appear in `git status`.
- **If a key is accidentally exposed:**
  1. **Revoke and rotate the key immediately** in your provider dashboard (for example, the Groq Console) so the leaked value cannot be used.
  2. **Remove the key from your working tree** and unstage the file if it has not been committed (`git reset HEAD <file>`), replacing it with a placeholder or moving it into `.env`.
  3. **Purge the key from Git history** if it was committed (`git commit --amend` for an unpushed tip commit, or `git filter-repo` for older commits) and force-push your fork branch if already pushed. Treat any pushed key as permanently compromised even after rewriting history.
  4. **Review provider usage logs** for unexpected activity, then place the newly rotated key in your local `.env`.

---

## Quality Checks Before Submitting a PR

Run linting, formatting, and the full test suite before committing (or install `pre-commit` hooks via `pip install pre-commit && pre-commit install` using [`.pre-commit-config.yaml`](.pre-commit-config.yaml)):

```bash
ruff check .
ruff format --check .
python -m pytest -v
```

### Guidelines
- Follow the formatting and lint rules defined in `pyproject.toml` (120-character line limit, Python 3.11 target).
- Keep functions modular and add unit tests under `tests/` for any new logic or bug fixes.
- Do not commit secrets, `.env` files, or generated vector store artifacts (`chroma_db/`).
- Avoid adding emojis in source files, documentation, commit messages, or pull request descriptions.
- Preserve path-traversal checks (`CWE-22`) and credential sanitization (`src/security.py`) on any API or ingestion changes.
- When adding recurring product names or technical terms to the documentation, add them in alphabetical order (without duplicates) to [`docs/wordlist.txt`](docs/wordlist.txt) so spell-checking tools do not flag them.

### Documentation-Only Checklist

If your PR only modifies Markdown or documentation files (`.md`, `docs/`), you can skip running `ruff check .`, `ruff format --check .`, and the full `python -m pytest -v` suite locally (unless you changed version numbers checked by `scripts/check_version.py` and `tests/test_version_consistency.py`). Complete these checks instead:

- [ ] **Preview rendering:** Check Markdown tables, headings, and fenced code blocks in your editor or GitHub preview.
- [ ] **Verify links:** Confirm relative file paths and anchors resolve; [`docs-links.yml`](.github/workflows/docs-links.yml) runs `lychee` across `README.md`, `CONTRIBUTING.md`, `SECURITY.md`, and `.github/PULL_REQUEST_TEMPLATE.md` (see [`.lycheeignore`](.lycheeignore)).
- [ ] **Update spell-check wordlist:** Add any new recurring product names or technical terms in alphabetical order to [`docs/wordlist.txt`](docs/wordlist.txt).
- [ ] **Check safety and style:** Confirm zero emojis and no real credentials in examples (use placeholders such as `your_groq_api_key_here`).

---

## Issue & Pull Request Workflow

1. Check open [Good First Issues](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee+-linked%3Apr) or review the [Architecture Map & Contributor Roadmap](https://github.com/ShashankS1011/advanced-hybrid-rag/discussions/70) before opening a new issue.
2. Comment on the issue you plan to work on and create a focused feature or fix branch from `main`.
3. Reference the tracking issue in your pull request description (e.g., `Fixes #<issue-number>`) and complete the pull request checklist (or the [Documentation-Only Checklist](#documentation-only-checklist) if your PR only touches documentation).
4. Ensure all GitHub Actions checks (CI tests, Ruff lint/format, CodeQL, Docker build) pass before requesting review.

---

## Reporting Security Vulnerabilities

Please do not open public issues for security vulnerabilities. Follow the private disclosure instructions in [SECURITY.md](SECURITY.md).


---

## Alternative setup with uv

If you prefer [uv](https://docs.astral.sh/uv/) to `pip` and a manual virtual
environment, you can use it instead of steps 2 and 3 above. The project
requires Python 3.11 or newer, as set in `pyproject.toml`.

1. Install uv. On macOS and Linux:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   On Windows, in PowerShell:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Close and reopen your terminal afterwards so `uv` is on your `PATH`, then
   check it with `uv --version`.

2. Clone your fork and move into it, as in step 1 above:

   ```bash
   git clone https://github.com/<your-username>/advanced-hybrid-rag.git
   cd advanced-hybrid-rag
   ```

3. Create the virtual environment and install the dependencies. `uv venv`
   creates a `.venv` folder, and `uv pip install` installs into it:

   ```bash
   uv venv --python 3.11
   uv pip install -r requirements.txt
   uv pip install ruff pytest
   ```

   The same commands work on Windows, macOS and Linux. If you do not have
   Python 3.11 or newer, `uv venv --python 3.11` downloads a suitable
   interpreter for you.

4. Activate the environment when you want `python`, `pytest` and `ruff` to
   come from `.venv`:

   ```bash
   source .venv/bin/activate
   ```

   On Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   On Windows Command Prompt:

   ```bat
   .venv\Scripts\activate.bat
   ```

   You can also skip activation and run tools through uv, for example
   `uv run pytest -v`.

5. Copy `.env.example` to `.env` and add your Groq API key, as in step 4
   above. Unit tests run offline with mocks and do not need a key.

6. Run the quality checks before submitting a pull request:

   ```bash
   ruff check .
   ruff format --check .
   python -m pytest -v
   ```

Notes:

- Do not commit `.venv/`, `.env`, or generated vector store artifacts.
- `uv pip install` does not write a lock file. If you use `uv sync` or
  `uv add` instead, check whether a `uv.lock` file appears and only commit
  it if a maintainer asks you to.
- If activation is blocked on Windows PowerShell, run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that
  terminal first, or use `uv run` and skip activation.
