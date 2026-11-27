"""PLAN_PROMPT_V2: blind A/B conclusion-match labels for two answer arms on the same questions.

usage (repo root):
  .venv/bin/python data/eval/caselaw_v1/ab_label.py build SPLIT RUN_A RUN_B OUT  -> OUT/packet-NN.md, OUT/key.json
  (labellers write OUT/labels-NN-{a,b}.jsonl: {"item": "A001", "verdict": "agree|partial|hedge|disagree"})
  .venv/bin/python data/eval/caselaw_v1/ab_label.py score SPLIT RUN_A RUN_B OUT  -> OUT/ab.json
SPLIT is dev or heldout. RUN_* hold verify.jsonl from eval_chat_pipeline.py verify.
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED, PACK, N_DECOY = 20261206, 8, 4
VERDICTS = ("agree", "partial", "hedge", "disagree")
HEADER = open(HERE / "humanl3.py", encoding="utf-8").read().split('HEADER = """', 1)[1].split('"""', 1)[0]
mode, split, run_a, run_b, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
DATASET = f"caselaw-v1-{split}"


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


items = {f"{DATASET}:{it['wid']}": it for it in jl(HERE / f"{split}.jsonl")}
runs = {"A": {r["key"]: r for r in jl(run_a / "verify.jsonl")}, "B": {r["key"]: r for r in jl(run_b / "verify.jsonl")}}
for arm, rows in runs.items():
    if set(rows) != set(items):
        raise SystemExit(f"arm {arm} covers {len(rows)} of {len(items)} questions")


def text(arm: str, key: str) -> str:
    return runs[arm][key].get("final_text") or "(답변 없음)"


def binom_one_sided(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


if mode == "build":
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    keys = sorted(items)
    rows = [{"key": k, "kind": "answer", "arm": arm, "answer": text(arm, k)} for k in keys for arm in "AB"]
    picks = rng.sample(keys, 2 * N_DECOY)
    for k in picks[:N_DECOY]:
        it = items[k]
        rows.append({"key": k, "kind": "restated", "arm": None,
                     "answer": f"결론부터 말씀드리면, {it['core']}\n\n관련 판결도 \"{it['quote']}\"라고 판단했습니다. 구체적인 사정은 전문가와 확인해 보시기 바랍니다."})
    for k in picks[N_DECOY:]:
        donor = rng.choice([d for d in keys if items[d]["corpus"] != items[k]["corpus"]])
        rows.append({"key": k, "kind": "swapped", "arm": "A", "donor": donor, "answer": text("A", donor)})
    for _ in range(1000):  # keep two answers to the same question out of one packet
        rng.shuffle(rows)
        if all(len({r["key"] for r in rows[i:i + PACK]}) == len(rows[i:i + PACK]) for i in range(0, len(rows), PACK)):
            break
    else:
        raise SystemExit("could not separate same-question answers")
    key, blocks = {}, []
    for i, r in enumerate(rows, 1):
        aid, it = f"A{i:03d}", items[r["key"]]
        key[aid] = {k: r.get(k) for k in ("key", "kind", "arm", "donor")}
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
    dec = [(L[(a, s)] == "agree") == (k["kind"] == "restated") for a, k in key.items() if k["kind"] != "answer" for s in "ab"]
    dec_acc = sum(dec) / len(dec)
    lab = {(k["arm"], k["key"]): (L[(a, "a")], L[(a, "b")]) for a, k in key.items() if k["kind"] == "answer"}
    strict = {ak: v[0] == v[1] == "agree" for ak, v in lab.items()}
    anydis = {ak: "disagree" in v for ak, v in lab.items()}
    n = len(items)
    l3 = {arm: sum(strict[(arm, k)] for k in items) / n for arm in "AB"}
    b_only = sum(strict[("B", k)] and not strict[("A", k)] for k in items)
    a_only = sum(strict[("A", k)] and not strict[("B", k)] for k in items)
    p = binom_one_sided(b_only, b_only + a_only)
    dis = {arm: sum(anydis[(arm, k)] for k in items) for arm in "AB"}
    guard = {arm: sum(bool(runs[arm][k].get("final_guard")) for k in items) for arm in "AB"}
    gates = {"1_delta>=0.10": l3["B"] - l3["A"] >= 0.10, "2_sign_p<0.05": b_only > a_only and p < 0.05,
             "3_disagree_rise<4": dis["B"] - dis["A"] < 4, "4_guard_rise<3": guard["B"] - guard["A"] < 3}
    report = {"decoy_accuracy": round(dec_acc, 3), "trusted": dec_acc >= 0.80,
              "L3": {a: f"{round(v * n)}/{n} = {v:.2f}" for a, v in l3.items()}, "delta": round(l3["B"] - l3["A"], 3),
              "b_only": b_only, "a_only": a_only, "sign_p_one_sided": round(p, 4), "any_disagree": dis, "guard_flagged": guard,
              "gates": gates, "verdict": ("PASS" if all(gates.values()) else "FAIL") if dec_acc >= 0.80 else "UNTRUSTED",
              "verdicts": {a: dict(Counter(v for (arm, _), pair in lab.items() if arm == a for v in pair)) for a in "AB"},
              "labeller_agreement_4way": f"{sum(v[0] == v[1] for v in lab.values())}/{len(lab)}"}
    m = HERE / "runs/dev-baseline/measure.json"
    if split == "dev" and m.exists():
        sup = {k: r["sup_cut"] for k, r in json.loads(m.read_text(encoding="utf-8"))["rows"].items()}
        report["by_support"] = {f"{a} sup_cut={b}": f"{sum(strict[(a, k)] for k in items if sup[k] == b)}/{sum(sup[k] == b for k in items)}"
                                for a in "AB" for b in (True, False)}
    report["rows"] = {k: {"A": lab[("A", k)], "B": lab[("B", k)]} for k in sorted(items)}
    (out / "ab.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=1))
