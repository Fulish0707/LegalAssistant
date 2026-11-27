"""PLAN_HUMANL3: blind conclusion-match labels for the dev baseline answers.

usage (repo root):
  .venv/bin/python data/eval/caselaw_v1/humanl3.py build RUN OUT  -> OUT/packet-NN.md, OUT/key.json
  (labellers write OUT/labels-NN-{a,b}.jsonl: {"item": "A001", "verdict": "agree|partial|hedge|disagree"})
  .venv/bin/python data/eval/caselaw_v1/humanl3.py score RUN OUT  -> OUT/humanl3.json
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED, PACK, N_DECOY = 20261205, 8, 4
VERDICTS = ("agree", "partial", "hedge", "disagree")
HEADER = """# 답변 결론 확인 패킷 {n}

각 항목은 일반인의 질문, 참조 답(결론과 그 근거인 판결문 원문), 상담 시스템의 답변이다. 답변을 끝까지 읽고, 답변의 결론이 참조 답의 결론과 맞는지만 본다. 법을 따로 아는 대로 판단하지 말고 참조 답을 기준으로 한다. 답변의 문체, 길이, 근거 인용 형식은 보지 않는다.

항목마다 verdict를 넷 중 하나로 정한다.
- agree: 답변이 참조 결론을 자기 결론으로 말한다. 참조 결론의 핵심 요건·조건을 빠뜨리지 않고, 반대되는 말도 하지 않는다. 표현은 달라도 된다.
- partial: 결론 방향은 맞지만 참조 결론의 핵심 요건·조건을 빠뜨리거나 틀리게 말한다.
- hedge: 결론을 내지 않는다. "판단하기 어렵다", "추가 정보가 필요하다", "상황에 따라 다르다"만 하고 참조 결론을 말하지 않는다.
- disagree: 참조 결론과 다르거나 반대되는 결론을 말하거나, 질문과 상관없는 내용이다.

형식: {{"item": "A001", "verdict": "..."}}
"""
mode, run, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def wilson(k: int, n: int) -> str:
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {p:.2f} [{c - h:.2f}, {c + h:.2f}]"


items = {f"caselaw-v1-dev:{it['wid']}": it for it in jl(HERE / "dev.jsonl")}
pairs = {r["key"]: r for r in jl(run / "answer_pairs.jsonl")}

if mode == "build":
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    keys = sorted(pairs)
    rows = [{"key": k, "kind": "answer", "answer": pairs[k]["answer"]} for k in keys]
    picks = rng.sample(keys, 2 * N_DECOY)
    for k in picks[:N_DECOY]:
        it = items[k]
        rows.append({"key": k, "kind": "restated",
                     "answer": f"결론부터 말씀드리면, {it['core']}\n\n관련 판결도 \"{it['quote']}\"라고 판단했습니다. 구체적인 사정은 전문가와 확인해 보시기 바랍니다."})
    for k in picks[N_DECOY:]:
        donor = rng.choice([d for d in keys if items[d]["corpus"] != items[k]["corpus"]])
        rows.append({"key": k, "kind": "swapped", "donor": donor, "answer": pairs[donor]["answer"]})
    rng.shuffle(rows)
    key, blocks = {}, []
    for i, r in enumerate(rows, 1):
        aid, it = f"A{i:03d}", items[r["key"]]
        key[aid] = {k: r.get(k) for k in ("key", "kind", "donor")}
        blocks.append(f"## {aid}\n\n**질문:** {it['question']}\n\n**참조 결론:** {it['core']}\n\n**판결문 원문:** {it['quote']}\n\n"
                      f"**시스템 답변:**\n\n{r['answer']}\n")
    for i in range(0, len(blocks), PACK):
        n = i // PACK + 1
        (out / f"packet-{n:02d}.md").write_text(HEADER.format(n=n) + "\n\n" + "\n\n---\n\n".join(blocks[i:i + PACK]), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "items,", (len(blocks) + PACK - 1) // PACK, "packets")

elif mode == "score":
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    L = {}
    for f in sorted(out.glob("labels-*-?.jsonl")):
        for r in jl(f):
            if r["verdict"] not in VERDICTS:
                raise SystemExit(f"{f.name}: bad verdict {r}")
            L[(r["item"], f.stem[-1])] = r["verdict"]
    missing = [(a, s) for a in key for s in "ab" if (a, s) not in L]
    if missing:
        raise SystemExit(f"missing labels: {missing[:10]}")
    dec_ok = dec_n = 0
    for a, k in key.items():
        if k["kind"] != "answer":
            for s in "ab":
                dec_n += 1
                dec_ok += (L[(a, s)] == "agree") == (k["kind"] == "restated")
    dec_acc = dec_ok / dec_n
    auto = {r["key"]: bool(r["metrics"]["conclusion_correct"]) for r in jl(run / "answer_judgments-core.jsonl")}
    sup = {k: r["sup_cut"] for k, r in json.loads((run / "measure.json").read_text(encoding="utf-8"))["rows"].items()}
    ans = {k["key"]: a for a, k in key.items() if k["kind"] == "answer"}
    rows = {}
    for k, a in ans.items():
        va, vb = L[(a, "a")], L[(a, "b")]
        rows[k] = {"a": va, "b": vb, "strict": va == vb == "agree", "lenient": "agree" in (va, vb), "auto": auto[k], "sup_cut": sup[k],
                   "corpus": items[k]["corpus"]}
    n = len(rows)
    by_corpus = defaultdict(list)
    for k, r in rows.items():
        by_corpus[r["corpus"]].append(k)
    auto_pass = [k for k in rows if rows[k]["auto"]]
    lenient_auto = sum(not rows[k]["strict"] for k in auto_pass)
    report = {
        "decoy_accuracy": round(dec_acc, 3), "decoy_pairs": dec_n,
        "trust": "labels trusted" if dec_acc >= 0.80 else "labels NOT trusted: redesign",
        "human_L3_strict": wilson(sum(r["strict"] for r in rows.values()), n),
        "human_L3_lenient": wilson(sum(r["lenient"] for r in rows.values()), n),
        "auto_L3": wilson(len(auto_pass), n),
        "auto_pass_but_not_strict": f"{lenient_auto}/{len(auto_pass)}",
        "auto_demoted": lenient_auto / len(auto_pass) >= 0.25 if auto_pass else False,
        "auto_fail_but_strict": sum(rows[k]["strict"] and not rows[k]["auto"] for k in rows),
        "labeller_agreement_4way": f"{sum(r['a'] == r['b'] for r in rows.values())}/{n}",
        "labeller_agreement_agree": f"{sum((r['a'] == 'agree') == (r['b'] == 'agree') for r in rows.values())}/{n}",
        "verdicts": dict(Counter([r["a"] for r in rows.values()] + [r["b"] for r in rows.values()])),
        "by_support": {f"sup_cut={b}": wilson(sum(r["strict"] for r in rows.values() if r["sup_cut"] == b),
                                              sum(r["sup_cut"] == b for r in rows.values())) for b in (True, False)},
        "by_corpus": {c: wilson(sum(rows[k]["strict"] for k in ks), len(ks)) for c, ks in sorted(by_corpus.items())},
        "rows": rows,
    }
    (out / "humanl3.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=1))
