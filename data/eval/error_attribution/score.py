"""Step 3: assign a cause per labeller (PLAN.md order), combine two labellers, apply the preregistered rules.

usage (repo root): .venv/bin/python data/eval/error_attribution/score.py PACKET_DIR
Reads PACKET_DIR/key.json and PACKET_DIR/labels-NN-a.jsonl, labels-NN-b.jsonl. Writes PACKET_DIR/score.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1])
key = json.loads((d / "key.json").read_text(encoding="utf-8"))
FAIR = ("RET", "CUT", "GEN", "OTHER")


def cause(lab):
    if lab["reference_fair"] == "no":
        return "REF"
    if lab["agree"] == "yes":
        return "GRADER"
    if lab["support"] == "none":
        return "RET"
    if lab["support"] == "cut_only":
        return "CUT"
    if lab["answer_vs_evidence"] in ("misread", "added"):
        return "GEN"
    return "OTHER"


labels = {"a": {}, "b": {}}
for f in sorted(d.glob("labels-*-?.jsonl")):
    who = f.stem[-1]
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            lab = json.loads(line)
            labels[who][lab["item"]] = lab
missing = [i for i in key if i not in labels["a"] or i not in labels["b"]]
if missing:
    raise SystemExit(f"missing labels for {len(missing)} items: {missing[:10]}")

items = {}
for i, k in key.items():
    ca, cb = cause(labels["a"][i]), cause(labels["b"][i])
    items[i] = {**k, "a": ca, "b": cb, "final": ca if ca == cb else "DISAGREE",
                "agree_a": labels["a"][i]["agree"], "agree_b": labels["b"][i]["agree"],
                "ave_a": labels["a"][i]["answer_vs_evidence"], "ave_b": labels["b"][i]["answer_vs_evidence"]}

wrong = [v for v in items.values() if not v["control"]]
ctrl = [v for v in items.values() if v["control"]]
finals = Counter(v["final"] for v in wrong)
fair = {c: finals[c] for c in FAIR}
n_fair = sum(fair.values())
share = {c: (fair[c] / n_fair if n_fair else 0.0) for c in FAIR}
disagree_rate = finals["DISAGREE"] / len(wrong) if wrong else 0.0
rules = []
if disagree_rate > 0.30:
    rules.append("INCONCLUSIVE: DISAGREE over 30% of wrong items")
else:
    if share["CUT"] >= 0.15:
        rules.append("CUT >= 15%: fix evidence composition first")
    if share["GEN"] >= 0.40:
        rules.append("GEN >= 40%: generation-structure change is worth a preregistered experiment")
    if share["RET"] >= 0.50:
        rules.append("RET >= 50%: retrieval is the main cause")
    if not rules:
        top = max(FAIR, key=lambda c: fair[c])
        rules.append(f"no rule met; largest cause {top} ({fair[top]}/{n_fair}); decide with the user")
by_cov = {cov: dict(Counter(v["final"] for v in wrong if v["covered"] == cov)) for cov in (True, False)}
report = {
    "wrong_items": len(wrong), "controls": len(ctrl), "finals": dict(finals), "fair_errors": n_fair, "fair_counts": fair,
    "fair_share": {c: round(x, 3) for c, x in share.items()}, "disagree_rate": round(disagree_rate, 3), "rules": rules,
    "wrong_by_retrieval_covered": {str(k): v for k, v in by_cov.items()},
    "controls_both_disagree_with_reference": sum(v["agree_a"] == "no" and v["agree_b"] == "no" for v in ctrl),
    "controls_answer_vs_evidence_misread_or_added_both": sum(v["ave_a"] in ("misread", "added") and v["ave_b"] in ("misread", "added") for v in ctrl),
    "labeller_cause_agreement_on_wrong": round(sum(v["a"] == v["b"] for v in wrong) / len(wrong), 3) if wrong else None,
    "items": items,
}
(d / "score.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "items"}, ensure_ascii=False, indent=1))
