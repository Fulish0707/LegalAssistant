"""PLAN6 3-4: eval-set v3 from two blind labellers comparing references with their source evidence.

usage (repo root): .venv/bin/python data/eval/retrieval_support/audit2_score.py PACKET_DIR
Writes PACKET_DIR/audit2.json and PACKET_DIR/kept_v3.json.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402

CUT = 1500
d = Path(sys.argv[1])
key = json.loads((d / "key.json").read_text(encoding="utf-8"))


def read_labels(folder: Path) -> dict[str, dict]:
    labels = {"a": {}, "b": {}}
    for f in sorted(folder.glob("labels-*-?.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                labels[f.stem[-1]][r["item"]] = r
    return labels


def wilson(k, n):
    if not n:
        return "-"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {p:.2f} [{c - h:.2f}, {c + h:.2f}]"


L = read_labels(d)
missing = [i for i in key if i not in L["a"] or i not in L["b"]]
if missing:
    raise SystemExit(f"missing labels: {missing[:10]}")
keep1 = {s: {i: L[s][i]["supports"] == "yes" and L[s][i]["answers"] == "yes" for i in key} for s in "ab"}
agree = sum(keep1["a"][i] == keep1["b"][i] for i in key) / len(key)
items = {(v["set"], v["key"]) for v in key.values()}
kept = {(key[i]["set"], key[i]["key"]) for i in key if keep1["a"][i] and keep1["b"][i]}

rows = {(r["set"], r["key"]): r for r in json.load(open(sj.EA / "runs/rows.json", encoding="utf-8"))}
verdicts = {r["cache_key"]: r["verdict"] for r in sj.jl(sj.CACHE) if r["status"] == "ok"}
core, hits = sj.cores(), sj.load_hits(str(HERE / "runs/top20.jsonl"))


def sup(item, full):
    return [verdicts.get(sj.cache_key(core[item], h["chunk"]["text"] if full else h["chunk"]["text"][:CUT])) == "states"
            for h in hits[item][:20]]


S = {(i, f): sup(i, f) for i in items for f in (False, True)}


def metrics(sel):
    sel = sorted(sel)
    n = len(sel)
    return {"n": n, "L3_agree": wilson(sum(rows[i]["agree"] for i in sel), n),
            "L1_covered": wilson(sum(rows[i]["covered"] for i in sel), n),
            "supported@5_cut": wilson(sum(any(S[i, False][:5]) for i in sel), n),
            "supported@5_full": wilson(sum(any(S[i, True][:5]) for i in sel), n),
            "supported@20_full": wilson(sum(any(S[i, True]) for i in sel), n),
            "statute": sum(rows[i]["statute"] for i in sel), "everyday": sum(i[0] == "everyday" for i in sel)}


prior_unfair = set()
for folder in (sj.EA / "runs/labels", HERE / "labels", HERE / "runs/gold"):
    pk, pl = json.loads((folder / "key.json").read_text(encoding="utf-8")), read_labels(folder)
    prior_unfair |= {(v["set"], v["key"]) for i, v in pk.items()
                     if i in pl["a"] and i in pl["b"] and pl["a"][i]["reference_fair"] == pl["b"][i]["reference_fair"] == "no"}
ek, el = json.loads((sj.EA / "runs/labels/key.json").read_text(encoding="utf-8")), read_labels(sj.EA / "runs/labels")
ref_wrong = {(v["set"], v["key"]) for i, v in ek.items() if i in el["a"] and i in el["b"]
             and (v["set"], v["key"]) in rows and not rows[(v["set"], v["key"])]["agree"]
             and el["a"][i]["reference_fair"] == el["b"][i]["reference_fair"] == "no"}
p_in = prior_unfair & items
r_in = ref_wrong & items
report = {"items": len(key), "keep_drop_agreement": round(agree, 3), "kept": len(kept),
          "rule": ("eval-set v3 = kept set" if agree >= 0.80 else "INCONCLUSIVE: agreement < 0.80, baseline stays v2")
          + ("; kept < 150, low power" if len(kept) < 150 else ""),
          "supports_no_both": sum(L["a"][i]["supports"] == L["b"][i]["supports"] == "no" for i in key),
          "answers_no_both": sum(L["a"][i]["answers"] == L["b"][i]["answers"] == "no" for i in key),
          "v2": metrics(items), "v3": metrics(kept), "dropped": metrics(items - kept),
          "report_only": {"prior_unfair_in_v2": len(p_in), "prior_unfair_dropped": len(p_in - kept),
                          "ref_wrong_in_v2": len(r_in), "ref_wrong_dropped": len(r_in - kept),
                          "dropped_without_prior_unfair": len((items - kept) - prior_unfair)}}
(d / "audit2.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
(d / "kept_v3.json").write_text(json.dumps([{"set": s, "key": k} for s, k in sorted(kept)], ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
