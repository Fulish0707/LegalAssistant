"""Step 2: blind packets of wrong answers plus 30 correct controls, 10 items per packet.

usage (repo root): .venv/bin/python data/eval/error_attribution/packet.py OUT_DIR [RUN_DIR]   (default runs/)
Writes OUT_DIR/packet-NN.md (labellers) and OUT_DIR/key.json (item -> question key, control flag; not for labellers).
"""
import json
import random
import sys
from pathlib import Path

SEED, CONTROLS, CHUNK, CUT = 20261126, 30, 10, 1500
F = Path(__file__).resolve().parent
FT = F.parent / "reports/chat_pipeline/final-test-2026-10-06"
out = Path(sys.argv[1])
RUN = Path(sys.argv[2]) if len(sys.argv) > 2 else F / "runs"
out.mkdir(parents=True, exist_ok=False)
rows = json.loads((RUN / "rows.json").read_text(encoding="utf-8"))
graded = [r for r in rows if r["graded"]]
wrong = [r for r in graded if not r["agree"]]
rng = random.Random(SEED)
controls = rng.sample([r for r in graded if r["agree"]], CONTROLS)
items = [(r, False) for r in wrong] + [(r, True) for r in controls]
rng.shuffle(items)

pairs, frozen = {}, {}
for s in ("formal", "everyday"):
    pairs[s] = {r["key"]: r for r in map(json.loads, open(RUN / s / "answer_pairs.jsonl", encoding="utf-8"))}
    frozen[s] = {r["key"]: r for r in map(json.loads, open(FT / f"{s}.frozen.jsonl", encoding="utf-8"))}

HEADER = """# 원인 분류 패킷 {n}

각 항목은 법률 질문 하나, 참조 답, 모델이 쓴 답변, 모델에 준 근거 5개 조각이다.
조각마다 "모델이 본 부분"(앞 1,500자)과 "모델이 보지 못한 뒷부분"이 나뉘어 있다. 모델은 뒷부분을 보지 못했다.

항목마다 아래 다섯 칸을 정해 JSON 한 줄로 쓴다.
- agree: 답변의 결론이 참조 답의 결론과 일치하는가. yes / partial / no
- reference_fair: 참조 답이 이 질문에 대한 적절한 결론인가(질문이 묻는 것에 답하고, 특정 사건에만 해당하는 결론이 아닌가). yes / no
- support: 참조 답의 결론을 뒷받침하는 내용이 근거 조각 어디에 있는가. shown(모델이 본 부분에 있음) / cut_only(보지 못한 뒷부분에만 있음) / none(어디에도 없음)
- answer_vs_evidence: 답변의 결론과 모델이 본 근거의 관계. faithful(본 근거대로 썼다) / misread(본 근거를 잘못 읽거나 반대로 썼다) / added(본 근거에 없는 내용으로 결론을 정했다)
- quote: 판단에 쓴 근거 문장을 40자 이내로. 없으면 ""

형식: {{"item": "E001", "agree": "...", "reference_fair": "...", "support": "...", "answer_vs_evidence": "...", "quote": "..."}}
"""

key, packets = {}, []
for i, (r, control) in enumerate(items, 1):
    item = f"E{i:03d}"
    key[item] = {"set": r["set"], "key": r["key"], "control": control, "covered": r["covered"], "statute": r["statute"]}
    p, fz = pairs[r["set"]][r["key"]], frozen[r["set"]][r["key"]]
    parts = [f"## {item}\n", f"**질문:** {p['question']}\n", f"**참조 답:** {p['reference']}\n", f"**모델 답변:**\n\n{p['answer']}\n"]
    for n, hit in enumerate(fz["hits"][:5], 1):
        c = hit["chunk"]
        text = c["text"]
        parts.append(f"### 근거 {n} · {c.get('title') or ''} ({c['document_type']})\n")
        parts.append(f"[모델이 본 부분]\n{text[:CUT]}\n")
        parts.append(f"[모델이 보지 못한 뒷부분]\n{text[CUT:] if len(text) > CUT else '(없음)'}\n")
    packets.append("\n".join(parts))

for n in range(0, len(packets), CHUNK):
    num = n // CHUNK + 1
    (out / f"packet-{num:02d}.md").write_text(HEADER.format(n=num) + "\n\n" + "\n\n---\n\n".join(packets[n:n + CHUNK]), encoding="utf-8")
(out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(wrong)} wrong + {len(controls)} controls = {len(items)} items, {(len(items) + CHUNK - 1) // CHUNK} packets -> {out}")
