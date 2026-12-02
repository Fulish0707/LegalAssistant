# System, Safety, Performance & Empirical Constraints

All engineering work must respect the verified hardware, runtime, legal-safety, and empirical boundaries below.

## 1. Hardware & Local Serving Budget (8 GB RTX 4060)

Verified in `configs/local.yaml` and `docs/spikes/005`, `006`, `008`:

- **GPU Residents:** `exaone3.5:7.8b` (Q4_K_M, `num_ctx: 12288`, `max_tokens: 2048`) + `BAAI/bge-reranker-v2-m3` (`device: cuda`, `dtype: float16`, `max_length: 512`, `local_files_only: true`). Peak measured VRAM is **7,636 / 8,188 MiB** (~7.64 / 8.19 GiB).
- **Mandatory CPU Embeddings:** `bge-m3` query embeddings **must** stay on CPU (`embedding.query_num_gpu: 0` in `configs/local.yaml`, `OLLAMA_EMBED_NUM_GPU=0` in webapp, `query_num_ctx: 1024`). Moving embeddings onto GPU causes OOM or model reloads.
- **Cross-Client Parameter Parity:** Both `legal_rag` and `webapp` must use matching `LEGAL_RAG__LLM__NUM_CTX` (`12288`) and embedding context (`1024`) so Ollama does not unload/reload models between client calls.
- **Single-Turn GPU Saturation:** One turn saturates the GPU end-to-end; running GPU stages concurrently does not meaningfully cut latency. Latency gains must come from fewer calls/tokens, CPU-side work, or streaming UX.
- **Model Licensing:** `exaone3.5:7.8b` is restricted to research and non-commercial use. Commercial deployment requires switching `LEGAL_RAG__LLM__BACKEND` / model.

## 2. Runtime & Data Constraints

- **Dual Python Environments:**
  - `legal_rag` backend (`pyproject.toml`): `requires-python = ">=3.11,<3.12"` managed via `uv`.
  - `webapp` Flask app (`webapp/requirements.txt`): Python `3.13`.
- **Active Corpora (5):** `criminal-v1`, `civil-v1`, `administrative-v1`, `ip-v1`, and `statute-api-full-v1` (315,058 article-level chunks from law.go.kr; `law_corpus: statute-api-full-v1`).
- **Hybrid Retrieval Profile (`configs/local.yaml`):** `k_dense: 100`, `k_sparse: 100`, `k_fused: 100`, `k_final: 5`, `sparse_weight: 0.75`, `leg_floor: 3`.
- **Prompt & Document Context Budgets:**
  - Legal evidence uses the head `1,500` chars per chunk (`rag.max_evidence_chars: 1500`).
  - Webapp sends at most `3` user-document passages (`CASE_DOCUMENT_LIMIT=3`, `CASE_DOCUMENT_CHARS=1000`, `CASE_DOCUMENT_MIN_SCORE=0.25`, `FOLLOW_UP_CHARS=12`), reaching ~9,250 input tokens worst-case (+2,048 output tokens, safely inside `12,288`).
- **Document OCR Analysis Limit:** `webapp/llm_ocr.py` truncates document analysis at `8,000` characters and performs **no legal retrieval**; outputs must retain truncation notices and unverified-citation warnings.

## 3. Legal Grounding, Safety & Security Invariants (Non-Negotiable)

- **Single Verified Path:** Never fall back silently to an unverified model when `LEGAL_RAG_URL` is unset or unreachable. Display an explicit service error instead.
- **Facts vs. Legal Authority:** Uploaded user documents (`D1..D3`) represent *case facts only*, never legal authority. Bare clause numbers (`제5조`) are exempt only without a law name; law-named citations (`주택임대차보호법 제5조`) must be grounded in legal evidence (or explicit user/prior-turn exemptions).
- **Draft vs. Final Answer:** Streamed `/v1/chat/stream` drafts are unverified. They must be clearly labeled (`작성 중 · 검증 전`), cleared on `draft_reset`, never persisted to SQLite, and completely replaced by the verified `final_response`.
- **Two-Layer Deterministic Verification:**
  1. Backend `Verifier` (`src/legal_rag/verification/verifier.py`): max `1` regeneration → strip unsupported sentences → reject if nothing remains.
  2. Webapp `citation_guard.py`: flags any remaining unsupported statute/case citations (`annotate_unsupported`) and appends `FIGURE_NOTICE` (`annotate_figures`) whenever answers include durations, dates, amounts, or rates.
- **Workspace Isolation & Security:**
  - Signed-cookie anonymous `session["user_id"]` is the sole workspace key for SQLite rows and Chroma metadata filtering; client payloads must never select another owner.
  - `SECRET_KEY` is mandatory outside `development` / `local` / `testing` environments.
  - Never serialize raw exception strings, internal identifiers, or user facts in API error responses.
  - Keep generated HTML reports sanitized via `webapp/html_sanitizer.py` (Bleach allowlist).
  - Keep the lease review action-policy pilot (`lease_review_v1`) strictly opt-in, idempotent (`request_id`), and isolated from real uploads and pinned cases.
- **Privacy Boundary:** Local Ollama keeps uploaded documents on-host; selecting Gemini (`LEGAL_RAG__LLM__BACKEND=gemini`) sends retrieved user document passages to Google.

## 4. Closed Empirical Dead Ends (Do Not Repeat Without a New Mechanism)

| Rejected Change | Measured Outcome | Source |
|---|---|---|
| Slimming JSON schema fields (`analyzer` / `answer` quotes & confidence) | Degrades clarification accuracy and citation verification; increases regenerations | `docs/experiments/`, `README.md` |
| `rag.hard_filter: true` on analyzer document kind | Drops gold Success@10 (`0.557 → 0.414`) | `configs/default.yaml` |
| Masking case figures (`rag.mask_case_figures`) | Model omits contract amounts (`7/9 → 1/9`) and leaks `(금액)` placeholders | `memory.md` |
| Strict law-name matching in `Verifier` | Rejects `3.2%` valid citations to catch `0.5%` law-name mismatches | `README.md` |
| QLoRA 4B adapters (legal & consult v1/v2/v4) | Scored below EXAONE 3.5 7.8B on blind criteria | `data/eval/answer_generation`, `adapter_consult_heldout*` |
| Prompt v2 & Court-Standard field (`caselaw_v1` dev) | Blind L3 moved `+0.03` (`p ≈ 0.40`, failed gate); EXAONE 7.8B hits extraction ceiling | `data/eval/caselaw_v1/RESULTS_STANDARD_FIELD.md` |
| Query-matched 1,500-char evidence window (`caselaw_v1` dev) | `supported@5` dropped (`34 → 32/61`); reranker kept chunk head in `170/224` cases | `data/eval/caselaw_v1/RESULTS_QUERY_WINDOW.md` |
| HyDE hypothetical legal-rule retrieval (`caselaw_v1` dev) | `supported@5` flat (`34 → 34`), `gold doc@5` dropped (`10 → 4`); 7.8B fabricates rules | `data/eval/caselaw_v1/RESULTS_HYDE.md` |
| Section-aware judgment rechunk Stage 1 (`administrative-struct1500-v1`, 1200/1500) | `supported@5` `12/20 → 13/20` (gained 3 / lost 2, `gold_doc@5` `7 → 6`, Stage 1 FAIL); `CUT` `0/3 → 2/3` & `DEEP` `0/2 → 1/2`, but `관계법령` dumps & unfiltered `constitutional_decision` `order` displaced `OK` holdings | `data/eval/caselaw_v1/RESULTS_SECTION_RECHUNK_STAGE1.md` (`exp/caselaw-section-chunking`) |
| Section-aware judgment rechunk Stage 1.5 (`administrative-struct1500-v2`, 1200/1500, `statute_excerpt` + `constitutional_decision` boilerplate filtered) | `supported@5` `12/20 → 14/20` (`+0.10`, gained `3` / lost `1`, `sign p = 0.3125`), `gold_doc@5` `7 → 5`, Stage 1 **FAIL** (cleared `lost <= 1`, missed `net_gain >= +3` and `gold_doc` non-decreasing); recovered Stage 1 regressions `W143` & `W113` and shrank index `205k → 159k`, but `W145` was displaced by `제1심 판결의 인용` / `헌재 전문` and single-section splits reduced cross-section lexical overlap on gold docs (`CUT 2/3`, `DEEP 1/2`, `MISS 0/2`, `RANK 0/1`) | `feat/caselaw-section-stage1-5` (`administrative-struct1500-v2` pilot on `caselaw_v1` dev) |

**Active Case-Law Bottleneck (`diag/error-attribution`, Stage 1 `2b51ad3`, Stage 1.5 `feat/caselaw-section-stage1-5`):** Across 27 unsupported `caselaw_v1` dev questions, `MISS` (`10`) and `CUT` (`8`) dominate because indexed judgment chunks carry `section_role = unknown` and `33%` of top-5 chunks are judgment headers (`주문`/`사건개요`). Stage 1.5 (`administrative-struct1500-v2`) separated `관련법리` (`legal_rule`) from `관계법령` (`statute_excerpt`), filtered `constitutional_decision` boilerplate (`order`/`facts`/`party_claim`/`mixed`), and shrank the index from `205,379` to `158,960` chunks — recovering `W143` and `W113` and lifting `supported@5` from `12/20` (`60%`) to `14/20` (`70%`, `lost=1`). However, `W145` was still displaced by `1. 제1심 판결의 인용` / `헌재 전문`, and pure single-section chunking dropped `gold_doc@5` (`7 → 5`), failing Stage 1 gates (`net_gain +2 < +3`, `gold_doc@5` decreasing). Do not scale pure single-section rechunking to Stage 2; next retrieval levers should combine contextual/parent-document signals or hybrid query/reranker improvements rather than further isolated rechunking.
