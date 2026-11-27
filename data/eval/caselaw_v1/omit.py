"""PLAN_OMIT: candidates for cores that drop a qualifier of the quote, and the v1.1 split.

usage (repo root):
  .venv/bin/python data/eval/caselaw_v1/omit.py scan    -> omit/review.jsonl (candidates + non-candidate sample)
  (Kei writes omit/labels.jsonl: {"wid": "W001", "omit": "yes"|"no", "note": "..."})
  .venv/bin/python data/eval/caselaw_v1/omit.py apply   -> dev_v1_1.jsonl, heldout_v1_1.jsonl, omit/omit.json
"""
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "omit"
SEED, N_SAMPLE = 20261204, 15
RULES = [
    (("특별한사정이없는한", "특별한사정이없으면"), ("특별한사정", "예외")),
    (("다만",), ("다만", "단,", "예외", "경우에는", "경우라도", "아니면")),
    (("한하여", "한해", "에한한다"), ("한하여", "한해", "만", "경우에만")),
    (("알면서", "알고", "인식하", "고의"), ("알면서", "알고", "인식", "고의")),
    (("원칙적으로",), ("원칙", "예외")),
    (("범위내", "범위에서", "범위안"), ("범위",)),
    (("경우가아닌한", "아니하는한", "않는한", "없는한", "아닌한"), ("않는한", "없는한", "아닌한", "않으면", "없으면", "아닌경우", "없을때", "예외")),
]
sq = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731
items = [json.loads(x) for x in open(HERE / "r1/items.jsonl", encoding="utf-8") if x.strip()]


def hits(it: dict) -> list[str]:
    q, c = sq(it["quote"]), sq(it["core"])
    return [trig[0] for trig, cues in RULES if any(t in q for t in trig) and not any(k in c for k in cues)]


if sys.argv[1] == "scan":
    OUT.mkdir(exist_ok=False)
    cands = [dict(it, triggers=hits(it), role="candidate") for it in items if hits(it)]
    rest = sorted((it for it in items if not hits(it)), key=lambda it: it["wid"])
    sample = [dict(it, triggers=[], role="sample") for it in random.Random(SEED).sample(rest, N_SAMPLE)]
    with open(OUT / "review.jsonl", "w", encoding="utf-8") as fh:
        for r in cands + sample:
            fh.write(json.dumps({k: r[k] for k in ("wid", "role", "triggers", "quote", "core")}, ensure_ascii=False) + "\n")
    print({"candidates": len(cands), "sample": len(sample)})
elif sys.argv[1] == "apply":
    review = {json.loads(x)["wid"]: json.loads(x) for x in open(OUT / "review.jsonl", encoding="utf-8")}
    labels = {json.loads(x)["wid"]: json.loads(x) for x in open(OUT / "labels.jsonl", encoding="utf-8") if x.strip()}
    if set(labels) != set(review):
        raise SystemExit(f"label/review mismatch: {sorted(set(review) ^ set(labels))[:10]}")
    drop = {w for w, r in labels.items() if r["omit"] == "yes"}
    counts = {}
    for name in ("dev", "heldout"):
        part = [json.loads(x) for x in open(HERE / f"{name}.jsonl", encoding="utf-8") if x.strip()]
        kept = [it for it in part if it["wid"] not in drop]
        with open(HERE / f"{name}_v1_1.jsonl", "w", encoding="utf-8") as fh:
            for it in kept:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        counts[name] = len(kept)
    role = lambda w: review[w]["role"]  # noqa: E731
    report = {"candidates": sum(role(w) == "candidate" for w in review),
              "candidates_omit": sum(role(w) == "candidate" for w in drop),
              "sample": sum(role(w) == "sample" for w in review),
              "sample_omit": sum(role(w) == "sample" for w in drop),
              "dropped": sorted(drop), "v1_1": sum(counts.values()), **{f"{k}_v1_1": v for k, v in counts.items()}}
    report["note"] = "v1.1 < 120: low power" if report["v1_1"] < 120 else ""
    (OUT / "omit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
