# Deterministic Invariants & Formal Verification Ledger

This document catalogs every deterministic invariant across the `legal_rag` backend and `webapp` runtime, maps how each invariant is proved or tested (`Z3 SMT`, `Hypothesis` property/stateful tests, or bounded empirical relaxations), and records real counterexamples surfaced and closed during verification.

## 1. Formally Proved Invariants (`tests/legal_rag/property/test_z3_proofs.py`)

| ID | Module & Symbol | Invariant Statement | Proof Method |
|---|---|---|---|
| **INV-AP-1** | `legal_rag/rag/action_policy.py` (`decide`) | `action == answer` holds iff `assessment_status == "valid"`, `len(evidence) > 0`, unique fact/evidence keys, zero unresolved blocking facts, and zero evidence gaps. | Z3 equivalence proof + exhaustive 512-state Python parity |
| **INV-AP-2** | `legal_rag/rag/action_policy.py` (`decide`) | `action == clarify` requires `not clarification_used` and non-blank question; `action == research` requires `not research_used` and zero blocking facts. | Z3 implication proof |
| **INV-VP-1** | `legal_rag/verification/policy.py` (`VerificationPolicy`) | For all `max_regenerations >= 0`, `decide(report, attempt)` terminates in `{accept, strip}` by `attempt <= max_regenerations`, never returns `regenerate` when `report.ok`, and `decide_after_strip` returns `reject` iff `evidence_required and not citations and not analysis.strip()`. | Z3 arithmetic & boolean proof |
| **INV-RET-1** | `legal_rag/retrieval/fusion.py` (`RRFFuser`), `hybrid.py` (`_dedup_per_doc`) | For `rrf_k >= 0, weight > 0, rank >= 1`, RRF contributions are strictly positive and strictly decreasing in `rank`; `_floor` cap satisfies `0 <= k // 2 <= k`; `_dedup_per_doc` preserves `count[doc_id] <= limit` for non-excluded types and `len(kept) <= k`. | Z3 Real/Int inductive proof |
| **INV-VER-1** | `legal_rag/verification/verifier.py` (`Verifier.verify`) | Named exemptions (`user_refs`, `prior_refs`) and `own_clauses` for `(L1, article)` never satisfy an assertion citing a distinct named statute `(L2, article)` (`L2 != L1`). | Z3 SMT lattice proof |

## 2. Counterexamples Found & Fixed (`main @ 32a3872`)

| ID | Original Defect | Reproducing Counterexample | Fix & Regression Coverage |
|---|---|---|---|
| **CE1** | `Verifier.verify()` inserted `ref.article` from `user_refs` into the shared `exempt` set checked against all `statute_refs`, allowing cross-law fabrication. | `Verifier().verify(summary="형법 제3조에 따릅니다.", user_refs=["주택임대차보호법 제3조"])` returned `ok=True`. | Split into `exempt_exact` and `exempt_bare_articles`; bare articles only excuse `ref.law_name is None` (`verifier.py`). |
| **CE2** | `Verifier._block_supports()` checked only `statute_refs[0]` and `cases[0]`. | `_block_supports(ev["민법 제1조"], "민법 제1조, 형법 제999조")` returned `True`. | Validate all extracted statute refs and all case refs in `reference` against the cited block (`verifier.py`). |
| **CE3** | `QueryCondenser.invented_facts()` used raw substring check `q_str not in user_squashed` and article-only statute matching. | `invented_facts("5년...", ["2025년 10월 1일"]) == []`; `invented_facts("5000만원", ["15000만원"]) == []`; `invented_facts("형법 제3조", ["민법 제3조"]) == []`. | Added digit/date boundary helper `_span_grounded_in_user()` (preserving valid `"10월 1일"` shortenings) and checked statute law names against window refs/text (`condenser.py`). |
| **CE4** | `webapp/citation_guard.py` used substring `case not in evidence` and non-spaced `CASE_RE` on answers. | `unsupported_citations("2023다1234", ["대법원 2023다123456 판결"]) == []`; spaced `"2023 다 1234"` bypassed check. | Extract exact tokens via `CASE_RE.findall(evidence)` and scan answers with `_SPACED_CASE_RE` (`citation_guard.py`). |
| **CE5** | `VerificationPolicy.strip()` lacked leading/trailing digit lookarounds. | Stripping `"2023다1234"` also deleted grounded `"2023다123456"` sentences from `summary` and `analysis`. | Compiled boundary-safe `_needle_pattern()` with `(?<![0-9])` / `(?![0-9])` and `(?!\s*의\s*\d)` (`policy.py`). |
| **CE6** | `webapp/chat_store.py` (`claim_chat_request`) never called `conn.commit()` on insert, so a duplicate collision calling `conn.rollback()` wiped the original claim. | Hypothesis `ChatStoreIsolationMachine` ran `claim(alice, req-1)` × 3 -> returned `[True, False, True]`. | Call `conn.commit()` before returning `True` in `claim_chat_request()` (`chat_store.py`). |

## 3. Property & Stateful Invariants (`tests/legal_rag/property/` & `webapp/tests/`)

- **Verification & Backfill (`test_verification_props.py`):** Traces commits `80833a7`, `a0259a0`, `25af22c`, `e467d87`, `0e20975`, `2f7c373`. Enforces cross-law non-leakage across `user_refs`/`own_clauses`/`prior_refs`, multi-ref `_block_supports`, `backfill_citations` idempotence & `CitationKind` fidelity, and `VerificationPolicy.strip` superstring preservation (`제3조의3`, `제3조의20`, `2023다123456`).
- **Condenser & Extraction (`test_condenser_and_refs_props.py`):** Traces `3ccb4a0`, `7f368fd`, `test_case_spacing`. Enforces duplicate-free first-occurrence ordering, whitespace-invariant case extraction, boundary-safe quantity grounding, and empty/zero-window identity pass-through.
- **Chunking & Retrieval (`test_retrieval_and_chunking_props.py`):** Traces `fc83262`, `ee94679`, PR `#38`, PR `#40`. Enforces `len(c.text) <= opts.max_chars`, unique IDs, contiguous `order`, `RRFFuser` sort/cap/floor bounds, `_dedup_per_doc` exclusion of `statute`, and sequential-vs-parallel `HybridRetriever` parity.
- **Stateful Equivalence & Workspace Isolation (`test_stateful_models.py`, `webapp/tests/test_invariants.py`):**
  - `InMemoryPolicyStateStore` ≡ `SQLitePolicyStateStore` across arbitrary action interleavings + monotone budget consumption.
  - `webapp/chat_store.py` strict multi-tenant `user_id` isolation + at-most-once `claim_chat_request` locking + non-reusable conversation numbering (`f73086a`, `6e95786`).
  - `webapp/citation_guard.py` short/full title matching (`daabd44`), generic word exclusion (`0d5ab6c`), truncated case isolation (`CE4`), and `FIGURE_NOTICE` triggering.
  - `webapp/turn_control.py` semaphore slot conservation under normal completion, exceptions, and early stream `.close()`, plus `PINNED_CASES_KEPT` recency eviction (`d0a953c`).
- **Retrieval & Verified Response Cache Isolation (`INV-CACHE-1`, `INV-CACHE-2`, `test_caching.py`, `test_cache_props.py`):**
  - **INV-CACHE-1 (`Orchestrator._response_cache`):** Only `policy_scope is None` single-turn (`not history`) answers passing `VerificationAction.accept`, `report.ok`, and zero unconfirmed case-source downgrades may populate the cache; cache keys bind normalized query + `Settings.hash()` + model name + SHA-256 of every uploaded user document `(name, text)` + ordered pinned chunk IDs; cache hits still persist user+assistant turns into `ConversationStore` so follow-up turns preserve full context.
  - **INV-CACHE-2 (`HybridRetriever._cache`, `TTLLRUCache`):** Entries are strictly bounded (`len <= max_entries`) with monotonic TTL expiry, preserve deep-copied `last_trace`, and never conflate differing `filters`, `k`, or `rerank_query`.

## 4. Documented Intentional Relaxations

- **Bare-article matching against evidence corpus (`verifier.py#L70`):** Evidence-side law-name mismatches remain lenient when bare article matches because strict evidence law-name matching rejected `3.2%` of valid citations to catch `0.5%` mismatches (`docs/constraints.md`). Only `user_refs`, `own_clauses`, `prior_refs`, and `_block_supports` enforce strict law binding.
- **Descriptive court labels without article or case number (`verifier.py#L93`):** Labels like `"서울고등법원 판결"` pass `_block_supports` if `source_id` exists in the bundle (`test_verification.py#L151`).
- **Shortened month-day dates in `invented_facts()` (`condenser.py`):** `"10월 1일"` passes when the user stated `"2025년 10월 1일"` (`test_condenser.py#L103`).
- **`STRIP_NOTE` in `strip().uncertainty`:** Preserves the names of removed ungrounded references for downstream transparency and eval parsing (`test_verification.py#L146`).
