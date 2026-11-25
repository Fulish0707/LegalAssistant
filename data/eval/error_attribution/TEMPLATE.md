# 틀린 답의 원인 나누기: 다시 쓰는 방법 (템플릿)

2026-11-25 진단(`PLAN.md`, `RESULTS.md`)을 다른 답변으로 다시 돌리는 절차다. 답변 모델, 프롬프트, 근거 구성을 바꾼 뒤 "틀린 답의 원인 분포가 바뀌었는가"를 볼 때 쓴다.

## 준비물

- 고정 검색: `data/eval/reports/chat_pipeline/final-test-2026-10-06/<set>.frozen.jsonl` (로컬 산출물, git에 없음)
- 참조 답: `data/eval/reports/chat_pipeline/testset-cleanup-2026-10-06/items.jsonl`
- 새 답변: 같은 고정 근거로 만든 `<dir>/<set>/verify.jsonl`
  `scripts/eval_chat_pipeline.py verify --out <dir>/<set> --questions final-test-2026-10-06/<set>.questions.jsonl --frozen final-test-2026-10-06/<set>.frozen.jsonl --overrides '<llm 설정>'`
- GPU: 채점 모델 qwen3:8b. 답변 모델과 동시에 돌리지 않는다.

## 순서

1. **새 PLAN을 먼저 커밋한다.** `PLAN.md`를 복사해 바꾼 것(답변·근거)과 해석 규칙을 적는다. 결과를 본 뒤 규칙을 바꾸지 않는다.
2. **채점**
   ```
   R=data/eval/error_attribution/runs-<tag>
   .venv/bin/python data/eval/error_attribution/prep.py --answers <dir> --run $R
   for s in formal everyday; do .venv/bin/python scripts/judge_answers.py judge --run $R/$s; done
   .venv/bin/python data/eval/error_attribution/report.py $R
   ```
   274개 채점에 약 15분.
3. **패킷:** `.venv/bin/python data/eval/error_attribution/packet.py $TMPDIR/ea-<tag> $R`
   - 패킷마다 글자 수를 잰다. 약 10만 자를 넘으면 `read_file` 한 번으로 다 읽히지 않는다.
4. **블라인드 분류:** 패킷마다 서브에이전트 두 명(a, b). 지시문은 `labeller_prompt.txt`에서 `{PACKET}`과 `{LABELS}`(`<dir>/labels-NN-a.jsonl`)를 바꿔 쓴다. 한 번에 10명까지.
5. **분류 점검** (자기 보고를 믿지 않는다)
   - 작업 기록 `~/.hermes/profiles/kei/cache/delegation/live/<id>/task-*.log`에서 `read_file(...)` 호출을 뽑아 자기 패킷만 읽었는지, 10만 자를 넘는 패킷은 이어 읽었는지 본다.
   - 라벨 파일마다 줄 수, id 범위, 허용 값을 검사한다.
6. **판정:** `.venv/bin/python data/eval/error_attribution/score.py $TMPDIR/ea-<tag>` → `score.json`. GEN 항목과 대조군 misread 몇 개는 원문을 직접 읽어 확인한다.
7. **기록:** `RESULTS.md`, `runs-<tag>/report.txt`, `rows.json`, 채점 결과, `labels/`(key, score, 라벨)를 `git add -f`로 커밋한다. `verify.jsonl` 복사본과 패킷은 넣지 않는다(다시 만들 수 있음).

## 비교할 때 주의

- 2026-11-25 기준값: 결론 일치 227/274, 틀린 47 = REF 20, RET 11, GEN 7, OTHER 4, CUT 0, DISAGREE 5. 대조군 misread 8/30.
- 분류자가 다르면 엄격도가 다르다. 두 답변 집합을 비교하려면 한 패킷 묶음에 섞어(키에 갈래 표시) 같은 분류자가 보게 한다.
- 결론 일치는 세부 오류를 세지 않는다. 생성 쪽 변경은 주장 단위 지표로 함께 잰다.
