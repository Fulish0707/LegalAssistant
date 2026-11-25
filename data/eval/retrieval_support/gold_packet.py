"""PLAN3 step 4: one gold-document chunk per question for two blind labellers.

usage (repo root): .venv/bin/python data/eval/retrieval_support/gold_packet.py GOLD.jsonl OUT_DIR
Shows the first "states" gold chunk, else the first "partial", else the first chunk. Writes packet-NN.md, key.json.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402

SEED, CHUNK = 20261129, 10
gold_path, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=False)
verdicts = {r["cache_key"]: r["verdict"] for r in sj.jl(sj.CACHE) if r["status"] == "ok"}
core = sj.cores()
pairs = {(s, r["key"]): r for s in ("formal", "everyday") for r in sj.jl(sj.EA / "runs" / s / "answer_pairs.jsonl")}
rows = [r for r in sj.jl(gold_path) if r["hits"]]
picked = []
for r in rows:
    item = (r["set"], r["key"])
    vs = [verdicts.get(sj.cache_key(core[item], h["chunk"]["text"][:sj.CUT])) for h in r["hits"]]
    if None in vs:
        raise SystemExit(f"{item} lacks judgments; run support_judge.py judge --hits {gold_path} --depth 999 first")
    rule = "states" if "states" in vs else ("partial" if "partial" in vs else "first")
    n = vs.index(rule) if rule != "first" else 0
    picked.append((item, n, rule))
random.Random(SEED).shuffle(picked)
HEADER = """# 근거 확인 패킷 {n}

각 항목은 법률 질문 하나, 참조 답, 문서 조각 하나다.

항목마다 아래 두 칸을 정해 JSON 한 줄로 쓴다.
- reference_fair: 참조 답이 이 질문에 대한 적절한 결론인가(질문이 묻는 것에 답하고, 특정 사건에만 해당하는 결론이 아닌가). yes / no
- states: 이 조각만 읽고 참조 답과 같은 결론을 낼 수 있는가. 같은 법령이나 같은 주제라는 것만으로는 no다. 판결이 같은 법리를 구체적인 사건에 적용해 같은 결론에 이르면 yes다. yes / no

형식: {{"item": "G001", "reference_fair": "...", "states": "..."}}
"""
key, blocks = {}, []
by_item = {(r["set"], r["key"]): r for r in rows}
for num, (item, n, rule) in enumerate(picked, 1):
    gid = f"G{num:03d}"
    chunk = by_item[item]["hits"][n]["chunk"]
    key[gid] = {"set": item[0], "key": item[1], "chunk_id": chunk["id"], "rule": rule}
    p = pairs[item]
    blocks.append("\n".join([f"## {gid}\n", f"**질문:** {p['question']}\n", f"**참조 답:** {p['reference']}\n",
                             f"### 조각 · {chunk.get('title') or ''} ({chunk['document_type']})\n", chunk["text"][:sj.CUT] + "\n"]))
for s in range(0, len(blocks), CHUNK):
    (out / f"packet-{s // CHUNK + 1:02d}.md").write_text(HEADER.format(n=s // CHUNK + 1) + "\n\n" + "\n\n---\n\n".join(blocks[s:s + CHUNK]), encoding="utf-8")
(out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(picked)} items ({sum(p[2] == 'states' for p in picked)} states, {sum(p[2] == 'partial' for p in picked)} partial) -> {out}")
