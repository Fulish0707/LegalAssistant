"""Step 1 report: L1 retrieval coverage x L3 conclusion agreement for the EXAONE answers.

usage (repo root): .venv/bin/python data/eval/error_attribution/report.py [RUN_DIR]   (default runs/)
Coverage is the 2026-10-06 definition (final-test-2026-10-06/report.py), copied unchanged.
Also writes <run>/rows.json (one row per question) for packet.py.
"""
import json
import sys
import math
import re
from pathlib import Path

F = Path(__file__).resolve().parent
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else F / "runs"
CP = F.parent / "reports/chat_pipeline"
FT = CP / "final-test-2026-10-06"
norm = lambda s: re.sub(r"[\s·ㆍ]+", "", s or "")  # noqa: E731
titles = json.loads((CP / "statute-api-pilot-2026-10-01/gold_statute_titles.json").read_text(encoding="utf-8"))
CITED = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
HEAD = re.compile(r"(?m)^(제\d+조(?:의\d+)?)[(\s]")
cited = lambda ref: {f"제{n}조" + (f"의{b}" if b else "") for n, b in CITED.findall(ref)}  # noqa: E731
jl = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731


def covered(pair, hits):
    g = pair["gold"][0]
    if "::statute::" not in g:
        return any(h["chunk"]["document_id"] == g for h in hits)
    law, arts = norm(titles.get(g, "")), cited(pair["reference"])
    return any(h["chunk"]["document_type"] == "statute" and norm(h["chunk"]["title"]) == law and
               ((h["chunk"].get("metadata") or {}).get("article") in arts or arts & set(HEAD.findall(h["chunk"]["text"])[:60])) for h in hits)


def wilson(k, n):
    if not n:
        return "-"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {p:.2f} [{c - h:.2f}, {c + h:.2f}]"


rows = []
for s in ("formal", "everyday"):
    fz = {r["key"]: r for r in jl(FT / f"{s}.frozen.jsonl")}
    pairs = {r["key"]: r for r in jl(RUN / s / "answer_pairs.jsonl")}
    jud = {r["key"]: r for r in jl(RUN / s / "answer_judgments-core.jsonl")}
    for k, p in pairs.items():
        j = jud.get(k, {})
        rows.append({"set": s, "key": k, "statute": "::statute::" in p["gold"][0], "covered": covered(p, fz[k]["hits"][:5]),
                     "kind": p["kind"], "graded": j.get("status") == "graded",
                     "agree": bool((j.get("metrics") or {}).get("conclusion_correct"))})
(RUN / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def line(label, sel, field="agree"):
    print(f"  {label:34} {wilson(sum(r[field] for r in sel), len(sel))}")


g = [r for r in rows if r["graded"]]
print(f"EXAONE 3.5 7.8B answers on the 2026-10-06 frozen evidence: {len(rows)} questions, graded {len(g)}, "
      f"kinds {sorted({r['kind'] for r in rows})}")
print("L1 retrieval covered (gold among the five chunks)")
line("all", rows, "covered")
print("L3 conclusion agreement, core rubric")
line("all", g)
for s in ("formal", "everyday"):
    line("   " + s, [r for r in g if r["set"] == s])
line("retrieval covered", [r for r in g if r["covered"]])
line("retrieval not covered", [r for r in g if not r["covered"]])
for name, f in (("statute, covered", lambda r: r["statute"] and r["covered"]), ("statute, not covered", lambda r: r["statute"] and not r["covered"]),
                ("other, covered", lambda r: not r["statute"] and r["covered"]), ("other, not covered", lambda r: not r["statute"] and not r["covered"])):
    line("   " + name, [r for r in g if f(r)])
wrong = [r for r in g if not r["agree"]]
print(f"wrong answers {len(wrong)}: retrieval covered {sum(r['covered'] for r in wrong)}, not covered {sum(not r['covered'] for r in wrong)}")
