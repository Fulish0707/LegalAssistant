# 판례형 세트 v1: 판결 구조·역할 기반 재청킹 Stage 1 파일럿 결과 (`administrative-struct1500-v1`, 2026-11-30)

계획: `PLAN_SECTION_RECHUNK.md`(a646eea). 산출물: `runs/dev-section-admin/`(`result.json`, `support_cache.jsonl`; `top5.jsonl`은 크기 때문에 커밋하지 않음, `section_rechunk_eval.py retrieve`로 재현 가능). 기준선 Qdrant 컬렉션(`legal_administrative_v1_ollama_bge_m3`, 86,724포인트)은 변경하지 않았다.

## 판정: Stage 1 탈락 (`FAIL`, Stage 2 미진행)

| 지표 (`administrative-v1` 20문항) | 기준선 (`administrative-v1`) | Stage 1 (`administrative-struct1500-v1`) | 게이트 |
| --- | ---: | ---: | --- |
| `supported@5` (앞 1,500자) | **12 / 20** (60.0%) | **13 / 20** (65.0%, `delta +0.05`) | 순증 `>= +3` ✗ (`+1`) |
| 신규 충족 / 상실 | — | **3 / 2** (부호 검정 `p = 0.50`) | 상실 `<= 1` ✗ (`2`) |
| `gold_doc@5` | **7 / 20** | **6 / 20** (`-1`) | 비감소 ✗ (`-1`) |
| 평균 검색 시간 | — | 2.59초/문항 | — |

- `dev-section-admin/support_cache.jsonl` 신규 판정 83건, 오류 0건(`result.json`의 `judge_errors: 1`은 기준선 `dev-baseline/support_cache.jsonl`의 기존 오류 행 1건에서 유래).

### 진단 분류별 변화 (`by_diag_class`)

| 분류 | 문항 | 기준선 `supported@5` | Stage 1 `supported@5` |
| --- | ---: | ---: | ---: |
| `CUT` | 3 | 0 / 3 | **2 / 3** (`W108`, `W123` 개선) |
| `DEEP` | 2 | 0 / 2 | **1 / 2** (`W121` 개선) |
| `RANK` | 1 | 0 / 1 | 0 / 1 |
| `MISS` | 2 | 0 / 2 | 0 / 2 |
| `OK` | 12 | **12 / 12** | **10 / 12** (`W113`, `W143` 상실) |

## 코퍼스 · 색인 실측 (`administrative-struct1500-v1`)

- 재청킹 필터: `statute` 문서 2,752건 제외, `judgment` 청크 중 `order`(31,500), `party_claim`(26,320), `mixed`(15,656), `facts`(7,801) 제외(`총 81,277개` 보일러플레이트 제거).
- 결과 코퍼스: 문서 34,573건 → 청크 **205,379개** (`judgment` 118,659, `constitutional_decision` 64,679, `legal_interpretation` 22,041; `max 1,500자`, `median 838자`).
- Qdrant 컬렉션(`legal_administrative_struct1500_v1_ollama_bge_m3`): `on_disk: true`, `205,379`포인트, `status: green`. 임베딩 `ollama:bge-m3` 100% GPU(`38.5 chunks/s`), `bm25.json` 생성(14:21:32)부터 `index.json` 완료(15:49:53)까지 약 **88분 21초**. 인덱싱·검색 후 호스트 여유 메모리 `4.7 Gi` / `30 Gi`.

## 문항별 원인 분석 (개선 3건 vs 상실 2건 + `gold_doc@5` 변화)

### 개선 (`3건`)
- **`W108` (`CUT` → 충족):** 기준선 상위 5개가 판결 헤더·주문과 무관 형사 판결에 걸렸으나, Stage 1은 출입국 강제퇴거 재량에 관한 `finding`/`legal_rule` 5건만 상위에 올렸다.
- **`W123` (`CUT` → 충족):** 기준선에서는 정답 판결 `344831`이 3,455자 blob이라 1,500자 절단에 가렸으나, Stage 1에서는 정확히 `4. 이 사건 처분의 적법 여부에 대한 판단 > 나. 구체적 판단 > 3)`(525자)이 1위로 올라왔다.
- **`W121` (`DEEP` → 충족):** 신뢰보호원칙 요건 판단(`finding`) 청크 3건(`341614`, `339358`, `347648`)이 2~4위에 진입했다.
- 이 외 `W116`, `W117`은 모두 `gold_doc@5`가 `False → True`로 개선됐고(기준선도 이미 다른 판결로 충족 상태), `W148`은 정답 판결의 인용 대목이 `facts`로 분류·제외됐음에도 다른 판결(`300772`, `344689`)의 `finding`으로 `supported@5`를 유지했다.

### 상실 (`2건`)
1. **`W143` (`OK` → 상실, 국유재산 무단점유 변상금):**
   - 기준선은 `339898`(판단), `statute`(국유재산법 제72조), `대법원-2011다76402`(civil-v1)를 잡았으나, Stage 1 상위 5개는 **`role=legal_rule`(`관계 법령` 조문 정의 인용 3건: `300395`, `344338`, `348903`)과 `constitutional_decision`의 `order`(`주 문` 1건: `181767`)**가 차지했다.
   - `legal_rule` 안에 **판결문 앞뒤에 단순 병기된 `관계법령`/`관련법령` 조문 발췌**가 `관련 법리`(법원 설시 법리)와 섞여 남았고, `constitutional_decision`은 역할 필터를 전혀 걸지 않아 `주 문` 청크까지 함께 들어온 것이 직접 원인이다.
2. **`W113` (`OK` → 상실, 진폐/난청 산재 입증책임):**
   - 기준선 1위(`300774`, 3,487자)는 1,500자 앞머리에 인과관계 일반 법리가 들어 있어 충족 판정을 받았으나, 재청킹된 `300774 · 2. ... > 라. 판단` 첫 조각(1,062자)이 처분 요지·업무상 재해 정의에서 끊기고 후속 일반 법리·다른 사건의 사실 판단(`344526`, `347978`, `342739`)이 상위 5개를 채웠다.
- 추가 관찰(`W120`, `gold_doc@5 True → False`): 기준선 1위였던 정답 판결 `342191`이 빠지고 5위에 `constitutional_decision` `order`(`165899`)가 들어왔으나, 1위 `340748`(판단)로 `supported@5`는 유지됐다.

## 해석 및 다음 단계 권고

1. **컷·깊이 병목(`CUT` 2/3, `DEEP` 1/2)을 실제로 푸는 신호는 확인**했으나, 단순 확장(`205k` chunks) 과정에서 **(a) `관계법령`/`관련법령` 조문 인용(`legal_rule`)과 (b) 미필터 `constitutional_decision`의 `주 문` 청크가 상위 5개를 잠식**해 기존 `OK` 2건을 잃으면서 순증이 +1에 머물렀다.
2. 따라서 현 설정 그대로 `civil-v1` / `criminal-v1` / `ip-v1` Stage 2(각 1.5~3시간 임베딩)로 확대하지 않는다.
3. 후속 선택지:
   - **정제 재실험(권고):** (i) `roles.py`에서 `관련법리`와 `관계법령`/`관련법령`(단순 조문 복붙)을 분리해 판단 시 `관계법령` 조문 덤프를 제외하고, (ii) `constitutional_decision`도 `order`/`facts`를 제외해 컬렉션을 `~120k` 이하로 줄인 뒤 Stage 1을 다시 측정하거나,
   - **원복·정리:** 테스트 컬렉션 `legal_administrative_struct1500_v1_ollama_bge_m3`과 로컬 데이터를 정리하고 다른 검색 개선 축으로 전환한다.
