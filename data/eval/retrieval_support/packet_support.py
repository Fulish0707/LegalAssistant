"""Held-out truth packets for the support judge: 80 questions not in the cause-split set, 10 per packet.

usage (repo root): .venv/bin/python data/eval/retrieval_support/packet_support.py OUT_DIR
Writes OUT_DIR/packet-NN.md and OUT_DIR/key.json. The model's answer is not shown; only question, reference, evidence.
"""
import json
import random
import sys
from pathlib import Path

SEED, N, CHUNK, CUT = 20261127, 80, 10, 1500
HERE = Path(__file__).resolve().parent
EA = HERE.parent / "error_attribution"
FT = HERE.parent / "reports/chat_pipeline/final-test-2026-10-06"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
used = {(v["set"], v["key"]) for v in json.loads((EA / "runs/labels/key.json").read_text(encoding="utf-8")).values()}
rows = json.loads((EA / "runs/rows.json").read_text(encoding="utf-8"))
pool = [r for r in rows if (r["set"], r["key"]) not in used]
rng = random.Random(SEED)
picked = rng.sample(pool, N)
pairs, frozen = {}, {}
for s in ("formal", "everyday"):
    pairs[s] = {r["key"]: r for r in map(json.loads, open(EA / "runs" / s / "answer_pairs.jsonl", encoding="utf-8"))}
    frozen[s] = {r["key"]: r for r in map(json.loads, open(FT / f"{s}.frozen.jsonl", encoding="utf-8"))}

HEADER = """# 근거 표기 패킷 {n}

각 항목은 법률 질문 하나, 참조 답, 검색된 근거 5개 조각이다.
조각마다 "모델이 본 부분"(앞 1,500자)과 "모델이 보지 못한 뒷부분"이 나뉘어 있다.

항목마다 아래 세 칸을 정해 JSON 한 줄로 쓴다.
- reference_fair: 참조 답이 이 질문에 대한 적절한 결론인가(질문이 묻는 것에 답하고, 특정 사건에만 해당하는 결론이 아닌가). yes / no
- support: 참조 답의 결론을 그 자체로 말하는 내용이 근거 조각 어디에 있는가. 같은 법령이나 같은 주제라는 것만으로는 부족하고, 그 조각만 읽고 같은 결론을 낼 수 있어야 한다. shown(모델이 본 부분에 있음) / cut_only(보지 못한 뒷부분에만 있음) / none(어디에도 없음)
- quote: 판단에 쓴 근거 문장을 40자 이내로. 없으면 ""

형식: {{"item": "H001", "reference_fair": "...", "support": "...", "quote": "..."}}
"""
key, packets = {}, []
for i, r in enumerate(picked, 1):
    item = f"H{i:03d}"
    key[item] = {"set": r["set"], "key": r["key"], "covered": r["covered"], "statute": r["statute"]}
    p, fz = pairs[r["set"]][r["key"]], frozen[r["set"]][r["key"]]
    parts = [f"## {item}\n", f"**질문:** {p['question']}\n", f"**참조 답:** {p['reference']}\n"]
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
print(f"{len(picked)} held-out items from a pool of {len(pool)}, {(len(picked) + CHUNK - 1) // CHUNK} packets -> {out}")
