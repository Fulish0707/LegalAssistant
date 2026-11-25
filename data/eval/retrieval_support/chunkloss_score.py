"""PLAN4 B3: ABSENT / SPLIT / IN_CHUNK / DISAGREE for the 11 documents, and the preregistered rule.

usage (repo root): .venv/bin/python data/eval/retrieval_support/chunkloss_score.py PACKET_DIR
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

CUT = 1500
d = Path(sys.argv[1])
key = json.loads((d / "key.json").read_text(encoding="utf-8"))
labels = {"a": {}, "b": {}}
for f in sorted(d.glob("labels-*-?.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            labels[f.stem[-1]][r["item"]] = r
missing = [i for i in key if i not in labels["a"] or i not in labels["b"]]
if missing:
    raise SystemExit(f"missing labels: {missing}")
squash = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731

per, invalid = {}, 0
for did, k in key.items():
    a, b = labels["a"][did], labels["b"][did]
    whole = squash("".join(k["chunks"]))
    if a["doc_states"] != b["doc_states"]:
        per[did] = "DISAGREE"
        continue
    if a["doc_states"] == "no":
        per[did] = "ABSENT"
        continue
    quotes = [squash(x["quote"]) for x in (a, b)]
    valid = [q for q in quotes if q and q in whole]
    invalid += len(quotes) - len(valid)
    if not valid:
        per[did] = "INVALID_QUOTES"
        continue
    in_chunk = any(q in squash(c[:CUT]) for q in valid for c in k["chunks"])
    per[did] = "IN_CHUNK" if in_chunk else "SPLIT"
c = Counter(per.values())
split = c["SPLIT"]
rule = ("SPLIT >= 5: chunking change becomes an experiment candidate" if split >= 5 else
        "SPLIT <= 2: drop chunking from the candidates" if split <= 2 else "3-4 SPLIT: report and decide with the user")
report = {"documents": len(key), "classes": dict(c), "invalid_quotes": invalid, "rule": rule, "items": per}
(d / "chunkloss.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
