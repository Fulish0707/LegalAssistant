# Engineering Rules & Minimal-Code Principles

These rules govern all product, backend, frontend, and evaluation changes in this repository.

## 1. Minimal-Code Doctrine ("Less Code for the Same Result")

1. **Delete, reuse, or simplify before adding code.** Every new line must justify its ongoing maintenance and test cost.
2. **Edit existing primitives in place.** Do not introduce wrapper classes, speculative abstractions, extra factories, or unused configuration knobs until a concrete second caller requires them.
3. **Zero new dependencies by default.** Do not add Python packages (`pyproject.toml`, `webapp/requirements.txt`) or JS/npm packages unless installed libraries and native browser APIs cannot solve the task.
4. **Keep `webapp/` zero-build vanilla JS.** Preserve the `window.LC` shell and page module pattern (`webapp/static/lc-*.js`). Do not introduce a bundler, React, or a CSS framework unless explicitly approved as a separate architecture decision.
5. **Prefer deterministic code guards over fragile prompt rules.** Empirical rounds (`docs/experiments/answer-quality-log-2026-10-06.md`) established that deterministic code filters (e.g., `analyzer` user-ref filtering, `prior_refs` scoping) fix failure modes cleanly, whereas prompt-only rules trade one error class for another.
6. **Clean up failed experiments.** Revert rejected experimental code and flags promptly rather than accumulating dead branches; only keep explicitly approved opt-in pilots.

## 2. Service & Module Boundaries

The repository runs two decoupled Python services in separate runtimes. Cross-service communication is strictly HTTP (`/v1/*`); **`webapp/` must never import `legal_rag`.**

- **Flask Web App (`webapp/`)**
  - Owns anonymous browser sessions (`session["user_id"]`), SQLite consultation history (`sqlite_db/`), per-browser Chroma user-document storage (`chroma_db/`), OCR upload handling (`webapp/llm_ocr.py`), SSE bridging, second-pass `webapp/citation_guard.py`, and UI rendering (`webapp/templates/`, `webapp/static/`).
  - Never implement legal corpus retrieval or primary citation verification here.
- **FastAPI Legal RAG Backend (`src/legal_rag/`)**
  - Owns corpus ingestion (`ingestion/`), Qdrant + BM25 hybrid retrieval (`retrieval/`), cross-encoder reranking (`reranking/`), turn orchestration (`rag/orchestrator.py`, `rag/context.py`), and deterministic verification (`verification/verifier.py`).
  - Keep `src/legal_rag/api/routes.py` thin: HTTP validation/marshaling only, zero business logic.

## 3. Pre-Registered Evaluation & Experiment Protocol

1. **One variable per experiment.** Isolate retrieval, context, prompt, and model changes so causality remains clear.
2. **Commit `PLAN*.md` before execution.** Record the hypothesis, target dataset split, metrics, pass/fail gates, and decision rule before running any eval.
3. **Protect held-out sets.** Never run or inspect held-out splits (`heldout*.jsonl`) unless the dev split passes every pre-registered gate.
4. **Account for stochastic variance.** Because generation temperature is non-zero (`0.2` default), measure run-to-run variance and use paired tests (e.g., sign test) rather than single-run deltas.
5. **Document failures.** Write `RESULTS*.md` for rejected experiments and revert the code so dead ends are never re-tested blindly.
6. **Smoke-test eval scripts on signature changes.** Whenever modifying `Orchestrator`, `Verifier`, or `ContextBuilder` signatures, run `scripts/eval_chat_pipeline.py` on a small sample immediately to catch interface breaks early.
7. **Case-law grading hierarchy.** On case-law questions, blind conclusion-match labeling (requiring decoy accuracy ≥ `0.80`) is the primary L3 metric; automated L3 grading is secondary only.

## 4. Verification & Documentation Gates

Run all relevant offline checks before concluding any code change (tests must stay fast and fully offline via mocked/fake LLM, Qdrant, and HTTP):

- **Backend tests:** `uv run pytest tests/legal_rag -q`
- **Webapp Python tests:** `python -m pytest webapp/tests -k 'not Live' -q`
- **Frontend JS tests:** `node --test webapp/tests/pilot_ui.test.js`
- **Lint:** `ruff check`

When user-visible behavior, configuration, or architecture changes, update `README.md`, `docs/README.md`, and UI screenshots in `docs/images/` in the same change (note: `판례 검색` is live-backed via `/v1/cases` and `/v1/law`, not sample data).
