"""Step 1: copy the EXAONE answers of 2026-11-23 into runs/ and build answer_pairs.jsonl for the grader.

usage (repo root): .venv/bin/python data/eval/error_attribution/prep.py
Writes runs/<set>/{verify.jsonl,arm.json,answer_pairs.jsonl}. Refuses to overwrite an existing run.
"""
import json
import shutil
from pathlib import Path

F = Path(__file__).resolve().parent
CP = F.parent / "reports/chat_pipeline"
SRC = CP / "numeric-eval-2026-11-23"
items = {(r["set"], r["key"]): r for r in map(json.loads, open(CP / "testset-cleanup-2026-10-06/items.jsonl", encoding="utf-8"))}
for s, full in (("formal", "formal169"), ("everyday", "everyday150")):
    out_dir = F / "runs" / s
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; use a new run directory")
    out_dir.mkdir(parents=True)
    for name in ("verify.jsonl", "arm.json"):
        shutil.copy2(SRC / s / name, out_dir / name)
    pairs = []
    for t in map(json.loads, open(out_dir / "verify.jsonl", encoding="utf-8")):
        it = items[(full, t["key"])]
        pairs.append({"key": t["key"], "dataset": t["dataset"], "kind": t["kind"], "question": it["question"], "reference": it["reference"],
                      "answer": t.get("final_text", ""), "gold": it["gold"], "evidence": t.get("evidence", [])})
    (out_dir / "answer_pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs), encoding="utf-8")
    print(s, len(pairs), "pairs")
