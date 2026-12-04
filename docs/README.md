# 문서 목차

이 폴더의 문서는 두 종류다. 현재 안내는 이 폴더의 최상위에 있다. 과거 실험 기록은 하위 폴더에 있다.

| 위치 | 내용 | 읽는 때 |
|---|---|---|
| `docs/*.md` | 현재 구현의 설치·실행·평가 안내 | 코드를 실행하거나 수정할 때 |
| `docs/experiments/` | 시험별 조건, 결과와 결정 | 같은 시험을 다시 하기 전에 |

## 현재 안내

- [개발 규칙 및 최소 코드 원칙](engineering-rules.md): 최소 코드 원칙, 서비스 경계, 실험·검증 규칙.
- [시스템·안전·성능 제약사항](constraints.md): 8GB GPU 예산, 근거·인용 검증 불변식, 기각된 실험 목록.
- [불변식 및 형식 증명 목록](invariants.md): 결정론적 안전 불변식, Z3 증명, 반례 수정(CE1–CE6), 캐시 격리 규칙.
- [보안 강화 안내](security-hardening.md): 토큰 인증, 작업 공간 격리, CORS/호스트/업로드 보안 설정.
- [검색 후 행동 정책 파일럿](action-policy-pilot.md): 임대차 파일럿 의사결정, 예산, 상태 저장 안내.
- [UX/UI 설계 기준](ux-ui-standards.md): 디자인 토큰, 스트리밍 DOM·신뢰 UX 계약, 정리 대상 UI.
- [법률 RAG 개발 안내](legal-rag-backend.md): 백엔드 설치, 자료 수집·색인, API.
- [평가 문서 목차](evaluation-index.md): 검색·답변 평가의 실행 안내와 유지되는 구현.
- [검색 진단](retrieval-diagnostics.md): 검색 설정 비교, 관련성 pool과 결과 해석.
- [Corpus relevance prompts](corpus-relevance-prompts.md): corpus별 관련성 채점.
- [채점기: core conclusion](answer-grader-core.md): 현재 답변 채점 방법.
- [Answer grader v3 calibration](answer-grader-v3-calibration.md): 저장 답변의 v2/v3 채점 비교.
- [Golden-answer comparison](golden-answer-comparison.md): 원본/구조 청크 답변 비교.
- [Integration roadmap](integration-roadmap.md): 웹 앱과 백엔드의 통합 단계.
- `images/`: README의 화면 그림.

## 시험 기록 (`experiments/`)

원자료는 `data/eval/reports/`에 있다. 이 폴더는 Git 제외 대상이므로 아래 문서가 Git에 남는 결과 기록이다.

답변 시간과 복구 (2026-10-06 ~ 10-12). 정리 상태는 [미채택 시험 정리 기록](experiments/unsuccessful-experiments-cleanup-2026-10-13.md)에 있다.

- [답변 품질 개선 작업 기록 (2026-10-06)](experiments/answer-quality-log-2026-10-06.md)
- [검증 후 답변 시간 측정](experiments/verified-chat-latency-2026-10-10.md)
- [답변 반복 억제와 구조화 복구](experiments/answer-recovery-latency-2026-10-10.md)
- [인용 처리 지연 개선](experiments/citation-latency-2026-10-11.md)
- [컨텍스트 실행 예산](experiments/context-budget-2026-10-11.md)
- [입력 근거 중복 제거](experiments/evidence-dedup-2026-10-11.md)
- [첫 생성 한도 비교](experiments/first-pass-budget-2026-10-11.md)
- [KV 캐시 정밀도](experiments/kv-cache-2026-10-11.md)
- [입력 처리 배치](experiments/prefill-batch-2026-10-11.md)
- [같은 최초 실패 입력의 복구 비교](experiments/recovery-fixed-failure-2026-10-11.md)
- [Temperature 0](experiments/temperature-zero-2026-10-11.md)
- [검증된 핵심 답변 우선 표시](experiments/core-first-2026-10-12.md)
- [실패 필드만 복구](experiments/partial-repair-2026-10-12.md)
- [답변 의미 검증](experiments/semantic-verification-2026-10-12.md)
- [요약 필드 우선 생성](experiments/summary-first-2026-10-12.md)

코드 리뷰와 후속 시험 (2026-10-14 ~ 10-16).

- [코드 리뷰 지적, 법령 이름 인용 검사, Ollama 0.40.4](experiments/code-review-fixes-2026-10-14.md)
- [답변 초안 스트리밍](experiments/answer-streaming-2026-10-17.md) (2026-10-17)

구조 청크.

- [구조 청크 시험](experiments/structural-civil.md): 채택하지 않았다. Qdrant 컬렉션은 2026-10-14에 삭제했다.

관련성 채점 prompt.

- [관련성 Judge 3차 프롬프트](experiments/relevance-judge-prompt-v3.md)
- [1·2차 비교와 3차 수정 근거](experiments/relevance-judge-v3-review.md)

## 새 문서의 위치

- 현재 구현의 안내는 최상위에 둔다.
- 날짜가 있는 시험 결과는 `experiments/`에 둔다.
