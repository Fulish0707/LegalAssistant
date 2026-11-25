"""PLAN4 B1: whole gold documents for the 11 fair NOSTATE questions of PLAN3.

usage (repo root): .venv/bin/python data/eval/retrieval_support/chunkloss_packet.py OUT_DIR
Writes packet-NN.md (2 items each), key.json (with each document's chunks, for chunkloss_score.py).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402
from legal_rag.retrieval.document import full_text  # noqa: E402
from legal_rag.schemas import Chunk  # noqa: E402

PER = 2
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
classes = json.loads((HERE / "runs/gold/classes.json").read_text(encoding="utf-8"))["items"]
targets = sorted(tuple(k.split("|")) for k, v in classes.items() if v["class"] == "NOSTATE" and not v["unfair_both"])
gold = {(r["set"], r["key"]): r for r in sj.jl(HERE / "runs/gold48.jsonl")}
pairs = {(s, r["key"]): r for s in ("formal", "everyday") for r in sj.jl(sj.EA / "runs" / s / "answer_pairs.jsonl")}
HEADER = """# 판결문 전문 확인 패킷 {n}

각 항목은 법률 질문 하나, 참조 답, 문서 전문 하나다. 문서 전체를 끝까지 읽는다.

항목마다 JSON 한 줄을 쓴다.
- doc_states: 이 문서 어디에서든 참조 답과 같은 결론을 낼 수 있는가. 같은 법령이나 같은 주제라는 것만으로는 no다. yes / no
- quote: doc_states가 yes이면 그 결론을 가장 직접 말하는 부분을 문서에서 글자 그대로 60자 이내로 옮긴다. no이면 "".

형식: {{"item": "D01", "doc_states": "...", "quote": "..."}}
"""
key, blocks = {}, []
for num, item in enumerate(targets, 1):
    groups = defaultdict(list)
    for h in gold[item]["hits"]:
        c = Chunk.model_validate(h["chunk"])
        groups[c.metadata.corpus_version].append(c)
    chunks = sorted(max(groups.values(), key=len), key=lambda c: c.order)
    text = full_text(chunks, chunks[0].id)[0]
    did = f"D{num:02d}"
    key[did] = {"set": item[0], "key": item[1], "gold": gold[item]["gold"], "chunks": [c.text for c in chunks], "chars": len(text)}
    p = pairs[item]
    blocks.append(f"## {did}\n\n**질문:** {p['question']}\n\n**참조 답:** {p['reference']}\n\n### 문서 전문 · {chunks[0].title or ''}\n\n{text}\n")
for i in range(0, len(blocks), PER):
    (out / f"packet-{i // PER + 1:02d}.md").write_text(HEADER.format(n=i // PER + 1) + "\n\n" + "\n\n---\n\n".join(blocks[i:i + PER]), encoding="utf-8")
(out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(targets)} documents, chars {[v['chars'] for v in key.values()]} -> {out}")
