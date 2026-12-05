# 판례형 세트 v1: 판결 구조·역할 기반 재청킹 검색 실험 계획 (2026-11-30)

인덱싱과 평가 실행 전에 커밋한다. 원인 진단(`RESULTS_DIAG_RANK.md`)과 HyDE 실험(`RESULTS_HYDE.md`)에서 확인한 핵심 병목은 다음과 같다.

- 기존 `*-v1` 코퍼스의 판결 조각은 역할 구분(`section_role`)이 모두 `unknown`이었고, 상위 5개 검색 결과의 33%(100/305)가 판결 첫 조각(주문·청구취지·사건개요)이었다.
- `caselaw_v1/dev.jsonl`(61문항) 전체를 원본 코퍼스에서 감사한 결과, 기준선(`*-v1`)에서는 정답 인용문 61건 모두 코퍼스에 존재하지만 **41/61(67.2%)이 조각의 1,500자 뒤(`CUT`)**에 있고 **39/61(63.9%)이 첫 조각(`order == 0`)**에 묻혀 있다.
- HyDE식 가상 법리 검색은 `supported@5` 34/61 -> 34/61(신규 8, 상실 8), `gold_doc@5` 10 -> 4로 탈락했다. 7.8B 모델이 만든 가상 법리가 아니라 색인·청킹 단위를 판결의 판단·법리 부분으로 재구성해야 한다.

## 1. 사전 구조 감사 결과 (`dev.jsonl` 61문항 및 코퍼스 200건 표본)

`ChunkingOptions(target_chars=1200, max_chars=1500, merge_threshold=400)` 적용 시 변화(`src/legal_rag/chunking/roles.py`, `korean_structure.py` 보완 전/후):

| 지표 | 기준선 (`*-v1`) | 구조 청킹 보완 전 | 구조 청킹 보완 후 |
| --- | ---: | ---: | ---: |
| 구조 파싱률 (`n=61`) | N/A | 58/61 (95.1%) | 58/61 (95.1%) |
| 정답 인용문 전체 일치 | 61/61 | 61/61 | 61/61 |
| 1,500자 이후 위치 (`CUT`) | **41/61 (67.2%)** | **0/61 (0.0%)** | **0/61 (0.0%)** |
| 첫 조각(`order == 0`) 포함 | **39/61 (63.9%)** | **0/61 (0.0%)** | **0/61 (0.0%)** |
| `finding + legal_rule` 비율 | 0/61 | 49/61 (80.3%) | **55/61 (90.2%)** |
| `finding + legal_rule + unknown` 비율 | — | 58/61 (95.1%) | **58/61 (95.1%)** |

보완 후 역할 분포(`n=61`): `finding` 43, `legal_rule` 12, `unknown` 3(미파싱 단문 3건), `facts` 1(`W148`), `order` 1(`W009`), `party_claim` 1(`W035`, `주장에 대하여`). 특히 `administrative-v1`(20문항)은 `finding` 13 + `legal_rule` 6 = **19/20(95.0%)**이 판단·법령 역할에 들어간다(`facts` 1, `order/party_claim/unknown/mixed` 0).

### 메모리 및 컬렉션 규모 제약 (`docs/constraints.md`)

기존 4개 판례 코퍼스(`civil-v1`, `criminal-v1`, `administrative-v1`, `ip-v1`)의 기준선 청크 수는 **496,620개**(여기에 `statute-api-full-v1` 315,058개 포함)이다. 800건 표본(코퍼스당 200건)으로 `1200/1500` 재청킹 규모를 추정한 결과:

- 전체 역할 유지 시 판결 청크만 **1,124,480개**(+ 비판결 문서 96,939건)로 기준선 대비 2배 이상 커져 과거 `*-struct800-v1` 삭제 사유였던 호스트/Qdrant 메모리 한계(`~15.5 GB`)를 넘긴다.
- 실질 근거 역할(`finding`, `legal_rule`, `unknown`)만 유지하고 상투적 보일러플레이트(`order`, `facts`, `party_claim`, `mixed`) 및 중복 `statute` 문서를 제외하면, `administrative-v1` 파일럿 기준 판결 청크가 ~131k 수준(`finding+legal_rule+unknown+mixed` 131,161 기준)으로 억제된다.

## 2. 단계별 실험 설계 (Stage 1 파일럿 -> Stage 2 전체 dev -> Stage 3 held-out)

모든 단계에서 질의 재작성, 하이브리드 검색(`k_dense=100`, `k_sparse=100`, `k_fused=100`, `leg_floor=3`, `sparse_weight=0.75`), 리랭커(`BAAI/bge-reranker-v2-m3`, `max_length=512`, fp16), 근거 길이 제한(`max_evidence_chars=1500`)은 운영 설정과 동일하게 고정한다.

### Stage 1: 단일 코퍼스 파일럿 (`administrative-struct1500-v1`)

- **재청킹 및 필터:** `administrative-v1`의 문서에서 중복 `statute` 문서(`statute-api-full-v1`이 담당)를 제외하고 `ChunkingOptions(target_chars=1200, max_chars=1500, merge_threshold=400)`으로 재청킹한 뒤, `judgment` 청크는 `section_role in {"finding", "legal_rule", "unknown"}`만 색인한다(`order`, `facts`, `party_claim`, `mixed` 제외).
- **격리 원칙:** 기존 `administrative-v1` Qdrant 컬렉션은 덮어쓰지 않고 별도 비교 컬렉션(`administrative-struct1500-v1`)으로 구축한다. 나머지 4개 코퍼스(`civil-v1`, `criminal-v1`, `ip-v1`, `statute-api-full-v1`)는 고정한다.
- **측정 대상:** `caselaw_v1/dev.jsonl` 중 `administrative-v1` 20문항(`supported@5` 앞 1,500자 기준 `support_judge.py`, `gold_doc@5`, 지연 시간, 컬렉션 메모리).
- **Stage 1 통과 기준 (모두 만족 시 Stage 2 진행):**
  1. `supported@5` 순증 `>= +3`건 / 20문항 (`+15pp` 이상).
  2. 기준선에서 충족됐다가 상실한 문항 `<= 1`건.
  3. `gold_doc@5` 비감소.

### Stage 2: 전체 4개 판례 코퍼스 Dev 평가 (`n=61`)

- Stage 1을 통과한 경우에만 `civil-v1`, `criminal-v1`, `ip-v1`에도 동일한 역할 필터·`1200/1500` 설정을 적용해 `caselaw_v1/dev.jsonl` 61문항 전체를 평가한다.
- **Stage 2 통과 기준 (`PLAN_HYDE.md`와 동일한 3개 게이트):**
  1. `supported@5` 차이 `>= +0.08` (61문항 중 순증 `>= +5`건).
  2. 신규 충족 vs 상실 문항의 정확 이항 부호 검정 단측 `p < 0.05`.
  3. 기준선에서 충족됐다가 잃은 문항 `<= 3`건.

### Stage 3: 보류 세트(`heldout`) 및 종합 검증

- Stage 2의 3개 게이트를 모두 통과한 경우에만 보류용 세트(`n=91`)에서 기준선 대비 1회 비교를 수행한다(동일 게이트).
- 보류 세트 통과 후, `configs/local.yaml` 반영 전 조문 검색(`statute-api-full-v1`) 비회귀 확인 및 답변 생성 포함 블라인드 L3 A/B 평가를 별도로 수행한다.

## 3. 한계와 위험 요소

- **역할 필터링에 따른 상실 가능성:** `facts`, `order`, `party_claim`을 색인에서 제외하므로 `W148`(인정사실 내 법리 서술), `W009`(제목 분리 없이 주문 뒤에 직권 판단이 이어진 형사 판결), `W035`(판단 하위 `~주장에 대하여`가 `party_claim`으로 분류된 사례)처럼 해당 역할로 분류된 인용은 검색 대상에서 빠진다. Stage 1/2 실패 원인에 `~주장에 대하여` 상실이 드러나면 별도 수정 계획을 세운다.
- **비판결 문서 규모:** `ip-v1`의 심결(`patent_trial_decision` 68,135건)과 `administrative-v1`/`criminal-v1`의 헌법재판·해석례도 `1200/1500` 적용 시 청크 수가 늘어나므로 Stage 2 전 메모리 실측치를 확인한다.
- **자동 판정기 한계:** `support_judge.py`(`qwen3:8b`)는 단일 계열 자동 판정기이며, 최종 채택 판단에는 Stage 3 블라인드 L3 평가가 필요하다.
