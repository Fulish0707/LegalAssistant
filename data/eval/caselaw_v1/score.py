"""PLAN 4: keep set, agreement, preregistered rule, dev/heldout split.

usage (repo root): .venv/bin/python data/eval/caselaw_v1/score.py RUN_DIR [RUN_DIR2 ...]
Several RUN_DIRs (main round + top-up round) are pooled. Writes the first RUN_DIR's parent:
score.json, and dev.jsonl / heldout.jsonl when the rule passes.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

SEED, TARGET, DEV_SHARE = 20261202, 120, 0.4
FIELDS = ("holding", "supports", "answers")
runs = [Path(p) for p in sys.argv[1:]]
pooled, decisions, both_no = [], [], Counter()
for d in runs:
    items = {json.loads(x)["wid"]: json.loads(x) for x in open(d / "items.jsonl", encoding="utf-8") if x.strip()}
    key = json.loads((d / "labels/key.json").read_text(encoding="utf-8"))
    L = {"a": {}, "b": {}}
    for f in sorted((d / "labels").glob("labels-*-?.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                L[f.stem[-1]][r["item"]] = r
    missing = [i for i in key if i not in L["a"] or i not in L["b"]]
    if missing:
        raise SystemExit(f"{d}: missing labels {missing[:10]}")
    for lid, wid in key.items():
        keep = [all(L[s][lid][f] == "yes" for f in FIELDS) for s in "ab"]
        decisions.append(keep[0] == keep[1])
        for f in FIELDS:
            both_no[f] += L["a"][lid][f] == L["b"][lid][f] == "no"
        if all(keep):
            pooled.append(items[wid])
agree = sum(decisions) / len(decisions)
checks = [json.loads((d / "check.json").read_text(encoding="utf-8")) for d in runs]
report = {"runs": [str(d) for d in runs], "documents": sum(c["documents"] for c in checks),
          "passed_code_checks": sum(c["passed"] for c in checks), "labelled": len(decisions),
          "keep_drop_agreement": round(agree, 3), "kept": len(pooled), "both_no": dict(both_no),
          "kept_by_corpus": dict(Counter(it["corpus"] for it in pooled))}
if agree < 0.80:
    report["rule"] = "INCONCLUSIVE: agreement < 0.80"
elif len(pooled) < TARGET and len(runs) == 1:
    report["rule"] = f"kept < {TARGET}: run the one top-up round (sample.py --skip 50 --per 25, 100 documents)"
else:
    report["rule"] = "caselaw set v1" + (f"; kept < {TARGET}, low power" if len(pooled) < TARGET else "")
    order = sorted(pooled, key=lambda it: it["wid"])
    random.Random(SEED).shuffle(order)
    n_dev = round(len(order) * DEV_SHARE)
    base = runs[0].parent
    for name, part in (("dev", order[:n_dev]), ("heldout", order[n_dev:])):
        with open(base / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for it in part:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    report["dev"], report["heldout"] = n_dev, len(order) - n_dev
(runs[0].parent / "score.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
