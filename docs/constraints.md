# System, Safety, Performance & Empirical Constraints

All engineering work must respect the verified hardware, runtime, legal-safety, and empirical boundaries below.

## 1. Hardware & Local Serving Budget (8 GB RTX 4060)

Verified in `configs/local.yaml` and `docs/spikes/005`, `006`, `008`:

- **GPU Residents:** `exaone3.5:7.8b` (Q4_K_M, `num_ctx: 12288`, `max_tokens: 2048`) + `BAAI/bge-reranker-v2-m3` (`device: cuda`, `dtype: float16`, `max_length: 512`, `local_files_only: true`). Peak measured VRAM is **7,636 / 8,188 MiB** (~7.64 / 8.19 GiB); `sentence-transformers 6.0.1` already runs `bge-reranker-v2-m3` with `sdpa`, `float16`, and internal length-sorted batching (`batch_size=16` optimal at `~2.80 s` / `1,271 MiB` torch peak for `k_fused=200`; `bs=32/64` slower and higher VRAM).
- **Mandatory CPU Embeddings:** `bge-m3` query embeddings **must** stay on CPU (`embedding.query_num_gpu: 0` in `configs/local.yaml`, `OLLAMA_EMBED_NUM_GPU=0` in webapp, `query_num_ctx: 1024`). Moving embeddings onto GPU causes OOM or model reloads.
- **Cross-Client Parameter Parity:** Both `legal_rag` and `webapp` must use matching `LEGAL_RAG__LLM__NUM_CTX` (`12288`) and embedding context (`1024`) so Ollama does not unload/reload models between client calls.
- **Single-Turn GPU Saturation & Parallel CPU/IO Legs:** One turn saturates the GPU end-to-end; running GPU stages concurrently does not meaningfully cut latency. By contrast, `HybridRetriever` overlaps `embed_query` (`~37 ms` CPU) with concurrent non-embedded BM25/Qdrant HTTP legs (`~562 ms → ~51 ms`), cutting Stage 2 retrieval latency (`3.499 s → 2.951 s` mean across 30 queries, `-0.548 s/query`) with **30/30** exact top-5 and trace parity and zero added GPU VRAM.
- **Model Licensing:** `exaone3.5:7.8b` is restricted to research and non-commercial use. Commercial deployment requires switching `LEGAL_RAG__LLM__BACKEND` / model.

## 2. Runtime & Data Constraints

- **Dual Python Environments:**
  - `legal_rag` backend (`pyproject.toml`): `requires-python = ">=3.11,<3.12"` managed via `uv`.
  - `webapp` Flask app (`webapp/requirements.txt`): Python `3.13`.
- **Active Corpora (5):** `criminal-struct1500-v2` (`235,212` chunks), `civil-struct1500-v2` (`344,836` chunks), `administrative-struct1500-v2` (`158,960` chunks), `ip-struct1500-v2` (`353,781` chunks), and `statute-api-full-v1` (`315,058` article-level chunks from law.go.kr; `law_corpus: statute-api-full-v1`). All 4 case-law corpora use Filter B structural `1200/1500/400` chunking (`--on-disk`), and the 4 superseded `*-v1` Qdrant collections were removed to stay within the host's 30 GiB RAM budget (keeping local `data/processed/*-v1` files intact).
- **Hybrid Retrieval Profile (`configs/local.yaml`):** `k_dense: 100`, `k_sparse: 100`, `k_fused: 200`, `k_final: 5`, `sparse_weight: 0.75`, `leg_floor: 3`, `max_chunks_per_doc: 1`, `dedup_exclude_document_types: [statute]` (`statute` must remain excluded because every article of a law shares one `document_id`).
- **Prompt & Document Context Budgets:**
  - Legal evidence uses the head `1,500` chars per chunk (`rag.max_evidence_chars: 1500`).
  - Webapp sends at most `3` user-document passages (`CASE_DOCUMENT_LIMIT=3`, `CASE_DOCUMENT_CHARS=1000`, `CASE_DOCUMENT_MIN_SCORE=0.25`, `FOLLOW_UP_CHARS=12`), reaching ~9,250 input tokens worst-case (+2,048 output tokens, safely inside `12,288`).
- **Document OCR Analysis Limit:** `webapp/llm_ocr.py` truncates document analysis at `8,000` characters and performs **no legal retrieval**; outputs must retain truncation notices and unverified-citation warnings.

## 3. Legal Grounding, Safety & Security Invariants (Non-Negotiable)

- **Single Verified Path:** Never fall back silently to an unverified model when `LEGAL_RAG_URL` is unset or unreachable. Display an explicit service error instead.
- **Facts vs. Legal Authority:** Uploaded user documents (`D1..D3`) represent *case facts only*, never legal authority. Bare clause numbers (`제5조`) are exempt only without a law name; law-named citations (`주택임대차보호법 제5조`) must be grounded in legal evidence (or explicit user/prior-turn exemptions). In `webapp/legal_backend.py`, `render()` pairs explicit `D#` citations with a deterministic filename-stem or user-document cue plus factual-token overlap fallback, raising live 15-case `"내 문서"` relevant recall from `3/10` to `9/10` with `0/5` heuristic-added false positives.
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
| Section-aware judgment rechunk Stage 1.5 in isolation (`administrative-struct1500-v2` at `k_fused=100`) | `supported@5` `12/20 → 14/20` (`+0.10`, `+3/−1`, `sign p = 0.3125`, `judge_errors = 1`), `gold_doc@5` `7 → 5`, Stage 1 **FAIL**; single-leg recall already found `19/20` gold docs (`18/20` dense, `W117` `#1` sparse), but 5-corpus RRF crowding at `k_fused=100` dropped `8/19` (`pool_gold = 11/20`) | PR #37 (`d22ffc3`), `caselaw_v1` dev rank trace (`administrative-struct1500-v2`) |
| Retrieval-only `k_fused=200 + dedup1` on baseline `v1` (without `struct1500-v2`) | Admin `n=20`: `14/20` (`+0.10`, `+3/−1`, **FAIL**); all-domain `n=61`: `34/61 → 36/61` (`+0.033`, `+6/−4`, `sign p = 0.3770`, `gold 10→11`, `civil 6→6`, `criminal 9→9`, `ip 7→7`, **FAIL**); without structural chunks, `CUT` quotes stay truncated past 1,500 chars | `caselaw_v1` dev ablation (`dev-ablation-kf200`) |
| Per-corpus balanced RRF cap (`20` or `30`/corpus) & `0.8 CE + 0.2 RRF` score blend | Balanced cap dropped `base_v1` to `11/20` (`−0.05`) and stalled `v2` at `14/20` (`pool_gold 11/20`); `0.8 CE + 0.2 RRF` blend regressed `v2` at both `k_fused=150` (`13/20`, `lost=2`) and `k_fused=200` (`14/20`, `lost=2`: `-W113,-W145`) | `caselaw_v1` dev fusion/rerank sweep (`dev-fusion-rerank`) |
| Dual `v1+v2` fusion (`k_fused=100`) & runtime boilerplate filter on top of `struct1500-v2` | Dual `v1+v2` scored `13/20` (`lost=2`: `-W113,-W145`, **FAIL**); runtime boilerplate filter added `0` gain over `struct1500-v2 + k_fused=200 + dedup1` (`16/20` unchanged) and `+0.38s` latency (`3.79s → 4.17s`) | `caselaw_v1` dev arms & ablation (`dev-stage15-arms`, `dev-ablation-kf200`) |
| Score-gated 2nd-chunk dedup (`second_chunk_min_ratio` in `{0.85, 0.90, 0.95}` & `unlimited`) | On `caselaw_v1` dev (`n=61`, `qwen3:8b`), all ratios tied Stage 2 `max_chunks_per_doc=1` at `44/61` (`+0/−0`, `gold_doc@5 = 16`, `+13/−3` vs `v1`); `4–5` queries changed top-5 without flipping support, while `unlimited` dropped `gold_doc@5` (`16 → 15`); stopped at dev gate and reverted | Phase 4 dev sweep (`feat/caselaw-dedup-attribution`) |

**Active Case-Law State & Stage 2 Adoption (`diag/error-attribution`, Stage 1.5 `d22ffc3`, Stage 2/3 adopted `2026-12-03`):** All 4 case-law corpora were rebuilt with Filter B (`1200/1500/400`, `--exclude-doc-type statute`, `--role-doc-type judgment constitutional_decision patent_trial_decision decision`, `--keep-role finding legal_rule unknown` → `1,092,789` chunks total) and adopted into `configs/local.yaml` with `k_fused: 200` and `max_chunks_per_doc: 1` (`dedup_exclude_document_types: [statute]`).
- **Stage 2 Dev (`caselaw_v1` `n=61`, `qwen3:8b`, `errors=0`):** `supported@5` `34/61 (55.7%) → 44/61 (72.1%, +16.4 pp, +12/−2, sign_p = 0.0065)`, `gold_doc@5` `10 → 16`, `mean_s = 3.74s` (**PASS** across all 4 domains: `admin 12→16/20`, `civil 6→9/16`, `criminal 9→11/15`, `ip 7→8/10`; `CUT 5/8`, `DEEP 2/3`, `MISS 2/10`, `RANK 3/6`, `OK 32/34`). Even `k_fused=100` (no dedup) passed on dev (`41/61`, `+11.5 pp`, `sign_p = 0.0461`), though `kf200 + dedup1` added `+3` net and `+4` gold docs.
- **Stage 3 Held-Out (`caselaw_v1` `n=91`, `qwen3:8b`, `errors=0`):** `supported@5` `51/91 (56.0%) → 64/91 (70.3%, +14.3 pp, +21/−8, sign_p = 0.0121)`, `gold_doc@5` `24 → 30`, retrieval `2.14s → 3.81s` (`admin 17→22/27`, `ip 16→21/25`, `criminal 8→11/19`, `civil 10→10/20`). Although `delta`, `sign_p`, and `gold_doc@5` passed, `lost = 8` exceeded the pre-registered `<= 3/5` loss gate (`8/8` quotes remained intact in `*-struct1500-v2`; `W039`/`W051`/`W014` still ranked their `#1–#2` gold doc but `max_chunks_per_doc=1` dropped a second chunk of those 6-chunk multi-issue judgments); adopted by explicit user decision.
- **Phase 4 `civil-v1` Held-Out Attribution (`n=20`: `10/20` supported, Stage 2 `max_chunks_per_doc=1`):** Reproducing held-out with parallel legs scored `66/91` overall (`admin 22/27`, `ip 22/25`, `criminal 12/19`, `civil 10/20`, `gold_doc@5 = 30/91`, `errors = 0`). Filter B dropped `0/10` failing `civil` judgments/quotes (`10/10` remain in `civil-struct1500-v2`). Misses split into `5/10` reranker ordering (`OUT_OF_CE_TOP5`: `bge-m3` dense found `#7–#24`, BM25 sparse missed `5/5`, 512-tok CE ranked `#7–#59`), `3/10` first-stage misses (`MISSED_BY_BOTH_LEGS`: `W086`, `W057`, `W087`), `1/10` fusion drop (`W069`, sparse `#71`, dense `None`), and `1/10` within-doc chunk selection (`W052`, CE `#2` lacked quote while `#3` had quote at `0.643` ratio).
- **Statute Non-Regression (`n=155`, `article-heldout`):** `formal` (`n=82`) held flat at `81/82 → 81/82` (`+0/−0`, `p=1.0`, `2.17s → 3.71s`) and `everyday` (`n=73`) moved `59/73 → 60/73` (`+3/−2`, `+0.014`, `p=1.0`, `2.18s → 3.80s`) — **PASS**.
- **Host RAM Constraint (`30 GiB`):** Keeping all 9 Qdrant collections (5 baseline + 4 `*-struct1500-v2`) open drove `./qdrant` RSS to `14.76 GiB` (`15,473,108 KiB`) and triggered Linux OOM when paired with an 8B Ollama model (`~8.5 GiB` RSS) + `CrossEncoder` + BM25; deleting the 4 superseded `*-v1` Qdrant collections reduced `./qdrant` RSS to `10.74 GiB` (`11,266,048 KiB`, `16 GiB` available RAM).
