"""PLAN2 steps 3-4: supported@k on the top-20 retrieval, then the blind calibration packets.

usage (repo root): .venv/bin/python data/eval/retrieval_support/calib_packet.py TOP20.jsonl OUT_DIR
Writes OUT_DIR/measure.json, OUT_DIR/packet-NN.md, OUT_DIR/key.json (not for labellers).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402

SEED, N_CAND, N_DECOY, CHUNK, KS = 20261128, 40, 20, 10, (1, 3, 5, 8, 10, 20)
top20, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=False)
verdicts = {r["cache_key"]: r["verdict"] for r in sj.jl(sj.CACHE) if r["status"] == "ok"}
core, ques, hits = sj.cores(), sj.questions(), sj.load_hits(top20)
pairs = {(s, r["key"]): r for s in ("formal", "everyday") for r in sj.jl(sj.EA / "runs" / s / "answer_pairs.jsonl")}

per_q, first_rank = {}, Counter()
for item, hs in hits.items():
    vs = [verdicts.get(sj.cache_key(core[item], h["chunk"]["text"][:sj.CUT])) for h in hs[:20]]
    if None in vs:
        raise SystemExit(f"{item} lacks judgments; run support_judge.py judge --hits {top20} --depth 20 first")
    per_q[item] = vs
    first_rank[next((n for n, v in enumerate(vs, 1) if v == "states"), 0)] += 1
n = len(per_q)
at = {k: sum(any(v == "states" for v in vs[:k]) for vs in per_q.values()) for k in KS}
gained = [i for i, vs in per_q.items() if "states" not in vs[:5] and "states" in vs[5:20]]
measure = {"questions": n, "supported_at": {str(k): at[k] for k in KS}, "supported_at_rate": {str(k): round(at[k] / n, 3) for k in KS},
           "g_raw": len(gained), "g_raw_rate": round(len(gained) / n, 3),
           "first_states_rank": {str(k): first_rank[k] for k in sorted(first_rank)},
           "same_top5_as_frozen": sum(r["same_top5_as_frozen"] for r in sj.jl(Path(top20)))}
(out / "measure.json").write_text(json.dumps(measure, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(measure, ensure_ascii=False, indent=1))

rng = random.Random(SEED)
cands = []
for item in gained:
    rank = next(n for n, v in enumerate(per_q[item][5:20], 6) if v == "states")
    cands.append((item, rank))
cands = rng.sample(cands, min(N_CAND, len(cands)))
cand_items = {i for i, _ in cands}
decoy_pool = [(i, r) for i, vs in per_q.items() for r, v in enumerate(vs[5:20], 6) if v != "states"]
decoy_pool.sort(key=lambda x: x[0] in cand_items)  # other questions first, then shuffled within groups by sampling
others = [d for d in decoy_pool if d[0] not in cand_items]
decoys = rng.sample(others if len(others) >= N_DECOY else decoy_pool, N_DECOY)
items = [(i, r, True) for i, r in cands] + [(i, r, False) for i, r in decoys]
rng.shuffle(items)

HEADER = """# 근거 확인 패킷 {n}

각 항목은 법률 질문 하나, 참조 답, 검색된 조각 하나다.

항목마다 아래 두 칸을 정해 JSON 한 줄로 쓴다.
- reference_fair: 참조 답이 이 질문에 대한 적절한 결론인가(질문이 묻는 것에 답하고, 특정 사건에만 해당하는 결론이 아닌가). yes / no
- states: 이 조각만 읽고 참조 답과 같은 결론을 낼 수 있는가. 같은 법령이나 같은 주제라는 것만으로는 no다. 판결이 같은 법리를 구체적인 사건에 적용해 같은 결론에 이르면 yes다. yes / no

형식: {{"item": "C001", "reference_fair": "...", "states": "..."}}
"""
key, blocks = {}, []
for num, (item, rank, cand) in enumerate(items, 1):
    cid = f"C{num:03d}"
    chunk = hits[item][rank - 1]["chunk"]
    key[cid] = {"set": item[0], "key": item[1], "rank": rank, "candidate": cand, "chunk_id": chunk["id"]}
    p = pairs[item]
    blocks.append("\n".join([f"## {cid}\n", f"**질문:** {p['question']}\n", f"**참조 답:** {p['reference']}\n",
                             f"### 조각 · {chunk.get('title') or ''} ({chunk['document_type']})\n", chunk["text"][:sj.CUT] + "\n"]))
for s in range(0, len(blocks), CHUNK):
    (out / f"packet-{s // CHUNK + 1:02d}.md").write_text(HEADER.format(n=s // CHUNK + 1) + "\n\n" + "\n\n---\n\n".join(blocks[s:s + CHUNK]), encoding="utf-8")
(out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(cands)} candidates + {len(decoys)} decoys -> {(len(items) + CHUNK - 1) // CHUNK} packets in {out}")
