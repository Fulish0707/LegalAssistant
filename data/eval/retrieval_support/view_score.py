"""PLAN5 2.4: candidate precision, corrected gap D = D_raw x p / n, and the preregistered rule.

usage (repo root): .venv/bin/python data/eval/retrieval_support/view_score.py PACKET_DIR
"""
import json
import math
import sys
from pathlib import Path


def wilson(k, n):
    if not n:
        return (0.0, 0.0)
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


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
cand = [i for i, k in key.items() if k["candidate"]]
agree = [i for i in cand if labels["a"][i]["states"] == labels["b"][i]["states"]]
yes = [i for i in agree if labels["a"][i]["states"] == "yes"]
p = len(yes) / len(agree) if agree else 0.0
lo, hi = wilson(len(yes), len(agree))
n = measure["questions"]
D, d_lo, d_hi = measure["d_raw"] * p / n, measure["d_raw"] * lo / n, measure["d_raw"] * hi / n


def zone(x):
    return "window" if x >= 0.05 else ("drop" if x < 0.02 else "between")


rule = {"window": "D >= 0.05: register the question-matched 1,500-char window on new held-out questions",
        "drop": "D < 0.02: the cut matters little; drop the window experiment",
        "between": "0.02 <= D < 0.05: report and decide with the user"}[zone(D)]
report = {**measure, "candidates": len(cand), "candidates_agree": len(agree), "candidates_both_yes": len(yes),
          "precision": round(p, 3), "precision_ci": [round(lo, 3), round(hi, 3)],
          "d": round(D, 3), "d_ci": [round(d_lo, 3), round(d_hi, 3)], "rule": rule, "ci_spans_zones": zone(d_lo) != zone(d_hi),
          "candidates_reference_unfair_both": sum(labels["a"][i]["reference_fair"] == labels["b"][i]["reference_fair"] == "no" for i in cand),
          "decoys": len(key) - len(cand),
          "decoys_both_yes": sum(labels["a"][i]["states"] == labels["b"][i]["states"] == "yes" for i in key if not key[i]["candidate"]),
          "labeller_agreement_all": round(sum(labels["a"][i]["states"] == labels["b"][i]["states"] for i in key) / len(key), 3)}
(d / "view.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
