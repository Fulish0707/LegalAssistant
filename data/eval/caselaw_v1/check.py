"""PLAN 2 code checks and PLAN 3 label packets.

usage (repo root): .venv/bin/python data/eval/caselaw_v1/check.py RUN_DIR
Reads RUN_DIR/docs.jsonl, writer_key.json, written-*.jsonl. Writes RUN_DIR/items.jsonl (passing items),
RUN_DIR/check.json, RUN_DIR/labels/packet-NN.md and RUN_DIR/labels/key.json.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

SEED, PACK, QMIN, QMAX, LEAK = 20261202, 8, 40, 400, 15
CASENO = re.compile(r"\d{2,4}\s*[가-힣]{1,3}\s*\d{2,}")
d = Path(sys.argv[1])
docs = {}
for line in open(d / "docs.jsonl", encoding="utf-8"):
    r = json.loads(line)
    docs[r["id"]] = r
wkey = json.loads((d / "writer_key.json").read_text(encoding="utf-8"))
squash = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731

written = {}
for f in sorted(d.glob("written-*.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            written[r["item"]] = r
missing = [w for w in wkey if w not in written]
if missing:
    raise SystemExit(f"missing writer lines: {missing[:10]}")

fails, items = Counter(), []
for wid, did in wkey.items():
    r = written[wid]
    if r.get("skip"):
        fails["skip"] += 1
        continue
    q, core, quest = r.get("quote", ""), r.get("core", ""), r.get("question", "")
    sq, sdoc, squest = squash(q), squash(docs[did]["text"]), squash(quest)
    reason = None
    if not (core and quest and q):
        reason = "empty_field"
    elif not QMIN <= len(q) <= QMAX:
        reason = "quote_length"
    elif sq not in sdoc:
        reason = "quote_not_verbatim"
    elif any(sq[i:i + LEAK] in squest for i in range(0, max(1, len(sq) - LEAK + 1))):
        reason = "question_copies_quote"
    elif CASENO.search(quest) or CASENO.search(core):
        reason = "case_number"
    if reason:
        fails[reason] += 1
        continue
    item = {"wid": wid, "doc_id": did, "corpus": docs[did]["corpus"], "in_training": docs[did].get("in_training", False),
            "question": quest, "core": core, "quote": q}
    items.append(item)
with open(d / "items.jsonl", "w", encoding="utf-8") as fh:
    for it in items:
        fh.write(json.dumps(it, ensure_ascii=False) + "\n")
report = {"documents": len(wkey), "passed": len(items), "dropped": dict(fails),
          "passed_by_corpus": dict(Counter(it["corpus"] for it in items))}
(d / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))

lab = d / "labels"
lab.mkdir(exist_ok=False)
order = items[:]
random.Random(SEED).shuffle(order)
HEADER = """# 판례 문항 확인 패킷 {n}

각 항목은 일반인의 질문, 참조 답(일반 결론 core와 판결문 인용), 그 판결문 전문이다. 판결문을 끝까지 읽는다. 법을 따로 아는 대로 판단하지 말고, 이 판결문과 맞는지만 본다.

항목마다 아래 세 칸을 정해 JSON 한 줄로 쓴다.
- holding: 인용이 이 판결문에서 법원이 스스로 판단한 부분인가. 당사자 주장, 원심 판단의 요약, 법원이 배척한 논리이면 no. yes / no
- supports: 인용이 core를 그대로 뒷받침하는가. core가 인용의 중요한 조건을 빼거나, 인용에 없는 조건·결론을 더했으면 no. yes / no
- answers: core가 질문에 대한 답인가. 질문에 나오지 않은 이 사건의 사실이 있어야 성립하는 결론이거나, 질문이 다른 것을 묻고 있으면 no. yes / no

형식: {{"item": "L001", "holding": "...", "supports": "...", "answers": "..."}}
"""
key, blocks = {}, []
for num, it in enumerate(order, 1):
    lid = f"L{num:03d}"
    key[lid] = it["wid"]
    doc = docs[it["doc_id"]]
    blocks.append(f"## {lid}\n\n**질문:** {it['question']}\n\n**참조 답 (core):** {it['core']}\n\n**인용:** {it['quote']}\n\n"
                  f"### 판결문 전문 · {doc['title']} ({doc['authority']})\n\n{doc['text']}\n")
for i in range(0, len(blocks), PACK):
    (lab / f"packet-{i // PACK + 1:02d}.md").write_text(HEADER.format(n=i // PACK + 1) + "\n\n" + "\n\n---\n\n".join(blocks[i:i + PACK]), encoding="utf-8")
(lab / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(order)} items -> {(len(blocks) + PACK - 1) // PACK} label packets")
