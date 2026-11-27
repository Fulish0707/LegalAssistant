"""PLAN_DISCRIM 2: decoy catch rate and the preregistered rule.

usage (repo root): .venv/bin/python data/eval/caselaw_v1/discrim_score.py RUN_DIR
Reads RUN_DIR/key.json and RUN_DIR/labels-NN-{a,b}.jsonl; writes RUN_DIR/discrim.json.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = ("holding", "supports", "answers")
EXPECT = {"swap_question": "answers", "swap_core": "supports", "party_quote": "holding", "subtle": "supports"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


d = Path(sys.argv[1])
key = json.loads((d / "key.json").read_text(encoding="utf-8"))
L = {}
for f in sorted(d.glob("labels-*-?.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            L[(r["item"], f.stem[-1])] = r
missing = [(i, s) for i in key for s in "ab" if (i, s) not in L]
if missing:
    raise SystemExit(f"missing labels: {missing[:10]}")
caught = kept_real = 0
by_type = defaultdict(lambda: [0, 0, 0])  # caught, expected-field no, pairs
for lid, k in key.items():
    for s in "ab":
        r = L[(lid, s)]
        drop = any(r[f] == "no" for f in FIELDS)
        if k["kind"] == "real":
            kept_real += not drop
        else:
            caught += drop
            t = by_type[k["type"]]
            t[0] += drop
            t[1] += r[EXPECT[k["type"]]] == "no"
            t[2] += 1
n_dec = 2 * sum(k["kind"] == "decoy" for k in key.values())
n_real = 2 * sum(k["kind"] == "real" for k in key.values())
rate = caught / n_dec
rule = "discriminates: v1 verified" if rate >= 0.80 else "does not discriminate: re-check v1 (separate plan)" if rate < 0.50 else "between gates: decide with the user"
report = {"decoy_catch_rate": round(rate, 3), "ci95": wilson(caught, n_dec), "caught": caught, "decoy_pairs": n_dec,
          "real_keep_rate": round(kept_real / n_real, 3), "real_pairs": n_real, "rule": rule,
          "by_type": {t: {"catch": f"{v[0]}/{v[2]}", "expected_field_no": f"{v[1]}/{v[2]}"} for t, v in by_type.items()}}
(d / "discrim.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
