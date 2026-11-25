"""PLAN3 step 5: classify the questions without top-20 support and apply the preregistered rule.

usage (repo root): .venv/bin/python data/eval/retrieval_support/gold_classify.py GOLD.jsonl PACKET_DIR
Writes PACKET_DIR/classes.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

gold_path, d = Path(sys.argv[1]), Path(sys.argv[2])
rows = {(r["set"], r["key"]): r for r in map(json.loads, open(gold_path, encoding="utf-8"))}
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
by_item = {(k["set"], k["key"]): (gid, k) for gid, k in key.items()}

per = {}
for item, r in rows.items():
    if not r["hits"]:
        per[item] = {"class": "CORPUS"}
        continue
    gid, k = by_item[item]
    a, b = labels["a"][gid], labels["b"][gid]
    unfair = a["reference_fair"] == b["reference_fair"] == "no"
    if a["states"] != b["states"]:
        c = "DISAGREE"
    elif a["states"] == "no":
        c = "NOSTATE"
    else:
        t, o = r["trace"][k["chunk_id"]], r["oracle"][k["chunk_id"]]
        if t["rerank"] is not None and t["rerank"] <= 20:
            c = "JUDGE_MISS"
        elif t["fused"] is not None:
            c = "RERANK"
        else:
            c = "RECALL-query" if o["fused"] is not None else "RECALL-index"
    per[item] = {"class": c, "unfair_both": unfair, "rule": k["rule"], "gid": gid,
                 "trace": r["trace"].get(k["chunk_id"]), "oracle": r["oracle"].get(k["chunk_id"])}

n = len(per)
top = Counter(v["class"].split("-")[0] for v in per.values())
sub = Counter(v["class"] for v in per.values())
fair = Counter(v["class"].split("-")[0] for v in per.values() if not v.get("unfair_both"))
lead, lead_n = top.most_common(1)[0]
rule = f"{lead} = {lead_n}/{n} >= 40%: next experiment on that side" if lead_n / n >= 0.40 else \
    f"no class reaches 40% (top two: {top.most_common(2)}); decide with the user"
report = {"questions": n, "classes": dict(top), "subclasses": dict(sub), "classes_reference_fair": dict(fair),
          "reference_unfair_both": sum(bool(v.get("unfair_both")) for v in per.values()),
          "rule": rule, "labeller_agreement": round(sum(labels["a"][g]["states"] == labels["b"][g]["states"] for g in key) / len(key), 3),
          "items": {f"{s}|{k}": v for (s, k), v in sorted(per.items())}}
(d / "classes.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "items"}, ensure_ascii=False, indent=1))
