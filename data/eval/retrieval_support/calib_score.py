"""PLAN2 step 5: candidate precision from two blind labellers, corrected gain G = G_raw x p, and the preregistered rule.

usage (repo root): .venv/bin/python data/eval/retrieval_support/calib_score.py PACKET_DIR
Reads PACKET_DIR/{measure.json,key.json,labels-NN-a.jsonl,labels-NN-b.jsonl}; writes PACKET_DIR/calib.json.
"""
import json
import math
import sys
from pathlib import Path

d = Path(sys.argv[1])
measure = json.loads((d / "measure.json").read_text(encoding="utf-8"))
key = json.loads((d / "key.json").read_text(encoding="utf-8"))
labels = {"a": {}, "b": {}}
for f in sorted(d.glob("labels-*-?.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            labels[f.stem[-1]][r["item"]] = r
missing = [i for i in key if i not in labels["a"] or i not in labels["b"]]
if missing:
    raise SystemExit(f"missing labels: {missing[:10]}")


def wilson(k, n):
    if not n:
        return (0.0, 0.0)
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


cand = [i for i, k in key.items() if k["candidate"]]
decoy = [i for i, k in key.items() if not k["candidate"]]
agree = [i for i in cand if labels["a"][i]["states"] == labels["b"][i]["states"]]
yes = [i for i in agree if labels["a"][i]["states"] == "yes"]
p = len(yes) / len(agree) if agree else 0.0
lo, hi = wilson(len(yes), len(agree))
n = measure["questions"]
g, g_lo, g_hi = measure["g_raw"] * p / n, measure["g_raw"] * lo / n, measure["g_raw"] * hi / n


def zone(x):
    return "rerank/k_final" if x >= 0.10 else ("queries/corpus/pool" if x < 0.05 else "between")


rule = {"rerank/k_final": "G >= 0.10: evidence is in the candidates but cut; rerank or k_final first",
        "queries/corpus/pool": "G < 0.05: little evidence in the top 20 either; queries, corpus, pool first",
        "between": "0.05 <= G < 0.10: report both and decide with the user"}[zone(g)]
report = {"g_raw": measure["g_raw"], "questions": n, "candidates": len(cand), "candidates_labeller_agree": len(agree),
          "candidates_both_yes": len(yes), "precision": round(p, 3), "precision_ci": [round(lo, 3), round(hi, 3)],
          "g": round(g, 3), "g_ci": [round(g_lo, 3), round(g_hi, 3)], "rule": rule,
          "ci_spans_zones": zone(g_lo) != zone(g_hi),
          "candidates_reference_unfair_both": sum(labels["a"][i]["reference_fair"] == labels["b"][i]["reference_fair"] == "no" for i in cand),
          "decoys": len(decoy), "decoys_both_yes": sum(labels["a"][i]["states"] == labels["b"][i]["states"] == "yes" for i in decoy),
          "labeller_agreement_all": round(sum(labels["a"][i]["states"] == labels["b"][i]["states"] for i in key) / len(key), 3)}
(d / "calib.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
