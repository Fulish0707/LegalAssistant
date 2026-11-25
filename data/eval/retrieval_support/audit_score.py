"""PLAN4 A3-A4: keep/drop sets from two blind labellers, and the old numbers recomputed on the kept set.

usage (repo root): .venv/bin/python data/eval/retrieval_support/audit_score.py PACKET_DIR
Writes PACKET_DIR/audit.json and PACKET_DIR/kept.json.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402

d = Path(sys.argv[1])
key = json.loads((d / "key.json").read_text(encoding="utf-8"))


def read_labels(folder: Path, pattern: str) -> dict[str, dict]:
    labels = {"a": {}, "b": {}}
    for f in sorted(folder.glob(pattern)):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                labels[f.stem[-1]][r["item"]] = r
    return labels


L = read_labels(d, "labels-*-?.jsonl")
missing = [i for i in key if i not in L["a"] or i not in L["b"]]
if missing:
    raise SystemExit(f"missing labels: {missing[:10]}")
keep_one = {s: {i: L[s][i]["answers"] == "yes" and L[s][i]["general"] == "yes" for i in key} for s in "ab"}
agree = sum(keep_one["a"][i] == keep_one["b"][i] for i in key) / len(key)
kept = {(key[i]["set"], key[i]["key"]) for i in key if keep_one["a"][i] and keep_one["b"][i]}
items = {(v["set"], v["key"]) for v in key.values()}


def wilson(k, n):
    if not n:
        return "-"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {p:.2f} [{c - h:.2f}, {c + h:.2f}]"


rows = {(r["set"], r["key"]): r for r in json.load(open(sj.EA / "runs/rows.json", encoding="utf-8"))}
verdicts = {r["cache_key"]: r["verdict"] for r in sj.jl(sj.CACHE) if r["status"] == "ok"}
core, hits = sj.cores(), sj.load_hits(str(HERE / "runs/top20.jsonl"))
sup = {it: [verdicts[sj.cache_key(core[it], h["chunk"]["text"][:sj.CUT])] == "states" for h in hs[:20]] for it, hs in hits.items()}


def metrics(sel):
    sel = sorted(sel)
    return {"n": len(sel), "L3_agree": wilson(sum(rows[i]["agree"] for i in sel), len(sel)),
            "L1_covered": wilson(sum(rows[i]["covered"] for i in sel), len(sel)),
            "supported@5": wilson(sum(any(sup[i][:5]) for i in sel), len(sel)),
            "supported@20": wilson(sum(any(sup[i][:20]) for i in sel), len(sel)),
            "statute": sum(rows[i]["statute"] for i in sel), "everyday": sum(i[0] == "everyday" for i in sel)}


prior = {}
for name, folder in (("error_attribution", sj.EA / "runs/labels"), ("heldout", HERE / "labels"), ("gold48", HERE / "runs/gold")):
    pk = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    pl = read_labels(folder, "labels-*-?.jsonl")
    both = {(v["set"], v["key"]): pl["a"][i]["reference_fair"] for i, v in pk.items()
            if i in pl["a"] and i in pl["b"] and pl["a"][i]["reference_fair"] == pl["b"][i]["reference_fair"]}
    prior[name] = {"items_with_agreed_prior": len(both),
                   "prior_fair_now_kept": sum(v == "yes" and k in kept for k, v in both.items()),
                   "prior_fair": sum(v == "yes" for v in both.values()),
                   "prior_unfair_now_dropped": sum(v == "no" and k not in kept for k, v in both.items()),
                   "prior_unfair": sum(v == "no" for v in both.values())}
report = {"items": len(key), "keep_drop_agreement": round(agree, 3), "kept": len(kept),
          "rule": ("eval-set v2 = kept set" if agree >= 0.80 else "INCONCLUSIVE: agreement < 0.80, baseline unchanged")
          + ("; kept < 150, low power" if len(kept) < 150 else ""),
          "answers_no_both": sum(L["a"][i]["answers"] == L["b"][i]["answers"] == "no" for i in key),
          "general_no_both": sum(L["a"][i]["general"] == L["b"][i]["general"] == "no" for i in key),
          "all": metrics(items), "kept_set": metrics(kept), "dropped_set": metrics(items - kept), "prior_labels": prior}
(d / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
(d / "kept.json").write_text(json.dumps([{"set": s, "key": k} for s, k in sorted(kept)], ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
