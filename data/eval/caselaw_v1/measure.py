"""PLAN_MEASURE: served-system baseline on the case-law v1 dev split (61 items). Held-out is never read.

usage (repo root):
  .venv/bin/python data/eval/caselaw_v1/measure.py questions RUN   -> RUN/questions.jsonl
  (eval_chat_pipeline.py freeze --questions RUN/questions.jsonl --out RUN; verify --frozen RUN/frozen.jsonl --out RUN)
  .venv/bin/python data/eval/caselaw_v1/measure.py pairs RUN       -> RUN/answer_pairs.jsonl
  (judge_answers.py judge --run RUN --conclusions RUN/core_conclusions.json)
  .venv/bin/python data/eval/caselaw_v1/measure.py support RUN     -> RUN/support_cache.jsonl (qwen3:8b, resumable)
  .venv/bin/python data/eval/caselaw_v1/measure.py score RUN       -> RUN/measure.json
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval_support"))
import support_judge as sj  # noqa: E402

DATASET, CUT, DEPTH = "caselaw-v1-dev", 1500, 5
mode, run = sys.argv[1], Path(sys.argv[2])
items = {f"{DATASET}:{it['wid']}": it for it in map(json.loads, open(HERE / "dev.jsonl", encoding="utf-8"))}
sq = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []


def wilson(k: int, n: int) -> str:
    if not n:
        return "-"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {p:.2f} [{c - h:.2f}, {c + h:.2f}]"


def grades() -> dict[str, dict]:
    return {r["key"]: r for r in jl(run / "answer_judgments-core.jsonl")}


def pair_of(key: str) -> dict:
    return next(r for r in jl(run / "answer_pairs.jsonl") if r["key"] == key)


def core_of(key: str, chat=None) -> dict:
    """The reference conclusion the core grader extracted (shared cache); computed here only for unanswered items."""
    from legal_rag.evaluation.answers.answer_judge_core import CORE_SYSTEM, _conclusion, _sha
    pair, path = pair_of(key), run / "core_conclusions.json"
    if chat is not None:
        c = _conclusion(chat, pair, path)
    else:
        c = json.loads(path.read_text(encoding="utf-8"))[_sha(CORE_SYSTEM, "ollama:" + sj.MODEL, pair["question"], pair["reference"])]
    return {"core": c["core"], "condition": c["condition"]}


if mode == "questions":
    run.mkdir(parents=True, exist_ok=False)
    with open(run / "questions.jsonl", "w", encoding="utf-8") as fh:
        for it in items.values():
            fh.write(json.dumps({"id": it["wid"], "dataset": DATASET, "query": it["question"],
                                 "relevant_document_ids": [it["doc_id"]]}, ensure_ascii=False) + "\n")
    print(len(items), "questions")
elif mode == "pairs":
    out = []
    for t in jl(run / "verify.jsonl"):
        it = items[t["key"]]
        out.append({"key": t["key"], "dataset": DATASET, "kind": t["kind"], "question": it["question"],
                    "reference": f"결론: {it['core']}\n판결문 원문: {it['quote']}", "answer": t.get("final_text", ""),
                    "gold": [it["doc_id"]], "evidence": t.get("evidence", [])})
    if {r["key"] for r in out} != set(items):
        raise SystemExit(f"verify.jsonl covers {len(out)} of {len(items)} questions")
    (run / "answer_pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(len(out), "pairs")
elif mode == "support":
    import httpx
    from legal_rag.llm import OllamaChatModel, StructuredOutputError
    chat = OllamaChatModel(model=sj.MODEL, base_url="http://localhost:11434", timeout=240.0, think=False, num_ctx=8192)
    cache_path = run / "support_cache.jsonl"
    done = {r["cache_key"] for r in jl(cache_path) if r["status"] == "ok"}
    frozen = {r["key"]: r for r in jl(run / "frozen.jsonl")}
    n = 0
    with open(cache_path, "a", encoding="utf-8") as fh:
        for key, it in items.items():
            core = core_of(key, chat)
            for hit in frozen[key]["hits"][:DEPTH]:
                for shown in {hit["chunk"]["text"][:CUT], hit["chunk"]["text"]}:
                    ck = sj.cache_key(core, shown)
                    if ck in done:
                        continue
                    row = {"cache_key": ck, "key": key, "chunk_id": hit["chunk"]["id"]}
                    try:
                        row.update(status="ok", **sj.judge_chunk(chat, it["question"], core, shown))
                        done.add(ck)
                    except (httpx.HTTPError, StructuredOutputError, ValueError) as error:
                        row.update(status="error", error=str(error)[:200])
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    n += 1
    print("judged", n, "chunks")
elif mode == "score":
    g, frozen = grades(), {r["key"]: r for r in jl(run / "frozen.jsonl")}
    verify = {r["key"]: r for r in jl(run / "verify.jsonl")}
    cache = jl(run / "support_cache.jsonl")
    verdicts = {r["cache_key"]: r["verdict"] for r in cache if r["status"] == "ok"}
    # A judgment that keeps failing (truncated JSON at temperature 0) counts as not "states"; counted in the report.
    failed = {r["cache_key"] for r in cache if r["status"] == "error"} - set(verdicts)
    verdicts.update({k: "judge_error" for k in failed})
    rows = {}
    for key, it in items.items():
        hits = frozen[key]["hits"][:DEPTH]
        grade = g[key]
        if grade.get("status") not in ("graded", "no_answer"):
            raise SystemExit(f"{key}: grade status {grade.get('status')}")
        core = core_of(key)

        def sup(full: bool) -> bool:
            vs = [verdicts.get(sj.cache_key(core, h["chunk"]["text"] if full else h["chunk"]["text"][:CUT])) for h in hits]
            if None in vs:
                raise SystemExit(f"{key}: missing support judgment; run support first")
            return any(v == "states" for v in vs)
        q40 = sq(it["quote"])[:40]
        rows[key] = {"corpus": it["corpus"], "in_training": it["in_training"], "kind": verify[key]["kind"],
                     "gold_doc": any(h["chunk"]["document_id"] == it["doc_id"] for h in hits),
                     "quote_chunk": any(h["chunk"]["document_id"] == it["doc_id"] and q40 in sq(h["chunk"]["text"]) for h in hits),
                     "quote_chunk_seen": any(h["chunk"]["document_id"] == it["doc_id"] and q40 in sq(h["chunk"]["text"][:CUT]) for h in hits),
                     "sup_cut": sup(False), "sup_full": sup(True),
                     "L3": bool(grade["metrics"]["conclusion_correct"])}

    def block(keys: list[str]) -> dict:
        n = len(keys)
        return {"n": n, **{m: wilson(sum(rows[k][m] for k in keys), n)
                           for m in ("gold_doc", "quote_chunk", "quote_chunk_seen", "sup_cut", "sup_full", "L3")}}
    allk = sorted(rows)
    groups = defaultdict(list)
    for k in allk:
        groups[f"corpus={rows[k]['corpus']}"].append(k)
        groups[f"in_training={rows[k]['in_training']}"].append(k)
        groups[f"sup_cut={rows[k]['sup_cut']}"].append(k)
    sup_yes = groups["sup_cut=True"]
    s_rate = sum(rows[k]["sup_cut"] for k in allk) / len(allk)
    l3_sup = sum(rows[k]["L3"] for k in sup_yes) / len(sup_yes) if sup_yes else 0.0
    rule = [msg for cond, msg in ((s_rate < 0.70, "supported@5 (1,500) < 0.70: retrieval/evidence is the first bottleneck"),
                                  (bool(sup_yes) and l3_sup < 0.80, "L3 | supported < 0.80: generation is also a bottleneck"))
            if cond] or ["baseline good: inspect the wrong answers"]
    report = {"support_judge_errors": len(failed), "all": block(allk), "groups": {name: block(ks) for name, ks in sorted(groups.items())}, "rule": rule,
              "kinds": dict(Counter(r["kind"] for r in rows.values())),
              "wrong": [{"key": k, **rows[k]} for k in allk if not rows[k]["L3"]], "rows": rows}
    (run / "measure.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("wrong", "rows")}, ensure_ascii=False, indent=1))
