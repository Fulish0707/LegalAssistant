"""PLAN5 2.2-2.3: supported@k in the 1,500-char and whole-chunk views on eval-set v2, and the blind calibration packet.

usage (repo root): .venv/bin/python data/eval/retrieval_support/view_packet.py OUT_DIR
Needs whole-view judgments of runs/top20.jsonl (SUPPORT_VIEW=full support_judge.py judge ... --depth 20).
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402

SEED, N_CAND, N_DECOY, CUT = 20261131, 30, 15, 1500
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
verdicts = {r["cache_key"]: r["verdict"] for r in sj.jl(sj.CACHE) if r["status"] == "ok"}
core, hits = sj.cores(), sj.load_hits(str(HERE / "runs/top20.jsonl"))
kept = [(r["set"], r["key"]) for r in json.load(open(HERE / "runs/audit/kept.json", encoding="utf-8"))]
pairs = {(s, r["key"]): r for s in ("formal", "everyday") for r in sj.jl(sj.EA / "runs" / s / "answer_pairs.jsonl")}


def v(item, h, full):
    text = h["chunk"]["text"]
    got = verdicts.get(sj.cache_key(core[item], text if full else text[:CUT]))
    if got is None:
        raise SystemExit(f"{item} lacks a {'full' if full else 'cut'} judgment; run the judge first")
    return got == "states"


cut = {i: [v(i, h, False) for h in hits[i][:20]] for i in kept}
full = {i: [v(i, h, True) for h in hits[i][:20]] for i in kept}
n = len(kept)
gained = [i for i in kept if not any(cut[i][:5]) and any(full[i][:5])]
measure = {"questions": n,
           "cut": {"supported@5": sum(any(x[:5]) for x in cut.values()), "supported@20": sum(any(x) for x in cut.values())},
           "full": {"supported@5": sum(any(x[:5]) for x in full.values()), "supported@20": sum(any(x) for x in full.values())},
           "d_raw": len(gained), "d_raw_rate": round(len(gained) / n, 3),
           "lost_at5": sum(any(cut[i][:5]) and not any(full[i][:5]) for i in kept)}
(out / "measure.json").write_text(json.dumps(measure, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(measure, ensure_ascii=False, indent=1))

rng = random.Random(SEED)
cands = [(i, next(r for r in range(5) if full[i][r] and not cut[i][r])) for i in gained]
cands = rng.sample(cands, min(N_CAND, len(cands)))
pool = [(i, r) for i in kept for r in range(5) if len(hits[i][r]["chunk"]["text"]) > CUT and not full[i][r] and not cut[i][r]]
decoys = rng.sample(pool, min(N_DECOY, len(pool)))
items = [(i, r, True) for i, r in cands] + [(i, r, False) for i, r in decoys]
rng.shuffle(items)
HEADER = """# 근거 확인 패킷

각 항목은 법률 질문 하나, 참조 답, 검색된 조각 하나다. 조각을 끝까지 읽는다.

항목마다 아래 두 칸을 정해 JSON 한 줄로 쓴다.
- reference_fair: 참조 답이 이 질문에 대한 적절한 결론인가(질문이 묻는 것에 답하고, 특정 사건에만 해당하는 결론이 아닌가). yes / no
- states: 이 조각만 읽고 참조 답과 같은 결론을 낼 수 있는가. 같은 법령이나 같은 주제라는 것만으로는 no다. 판결이 같은 법리를 구체적인 사건에 적용해 같은 결론에 이르면 yes다. yes / no

형식: {"item": "V001", "reference_fair": "...", "states": "..."}
"""
key, blocks = {}, []
for num, (item, rank, cand) in enumerate(items, 1):
    vid = f"V{num:03d}"
    chunk = hits[item][rank]["chunk"]
    key[vid] = {"set": item[0], "key": item[1], "rank": rank + 1, "candidate": cand, "chunk_id": chunk["id"], "chars": len(chunk["text"])}
    p = pairs[item]
    blocks.append("\n".join([f"## {vid}\n", f"**질문:** {p['question']}\n", f"**참조 답:** {p['reference']}\n",
                             f"### 조각 · {chunk.get('title') or ''} ({chunk['document_type']})\n", chunk["text"] + "\n"]))
for s in range(0, len(blocks), 15):
    (out / f"packet-{s // 15 + 1:02d}.md").write_text(HEADER + "\n\n" + "\n\n---\n\n".join(blocks[s:s + 15]), encoding="utf-8")
(out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(cands)} candidates + {len(decoys)} decoys -> {out}")
