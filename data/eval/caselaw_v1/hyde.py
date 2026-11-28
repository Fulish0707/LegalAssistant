"""PLAN_HYDE: search with a hypothetical legal-rule passage written from the question.

usage (repo root, .env loaded):
  .venv/bin/python data/eval/caselaw_v1/hyde.py generate RUN  -> RUN/hyde.jsonl (exaone3.5:7.8b, temperature 0)
  .venv/bin/python data/eval/caselaw_v1/hyde.py retrieve RUN  -> RUN/top5.jsonl (arms H and Hq)
  .venv/bin/python data/eval/caselaw_v1/hyde.py support RUN   -> RUN/support_cache.jsonl (qwen3:8b, resumable)
  .venv/bin/python data/eval/caselaw_v1/hyde.py score RUN     -> RUN/hyde.json
"""
import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "runs/dev-baseline"
sys.path.insert(0, str(HERE.parent / "retrieval_support"))
import support_judge as sj  # noqa: E402

CUT, DEPTH, DATASET = 1500, 5, "caselaw-v1-dev"
GEN_MODEL = "exaone3.5:7.8b"
HYDE_SYSTEM = (HERE / "prompts/hyde_system.md").read_text(encoding="utf-8")
mode, run = sys.argv[1], Path(sys.argv[2])
sq = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []


items = {f"{DATASET}:{it['wid']}": it for it in jl(HERE / "dev.jsonl")}
frozen = {r["key"]: r for r in jl(BASE / "frozen.jsonl")}
pairs = {r["key"]: r for r in jl(BASE / "answer_pairs.jsonl")}


def core_of(key: str) -> dict:
    from legal_rag.evaluation.answers.answer_judge_core import CORE_SYSTEM, _sha
    pair = pairs[key]
    c = json.loads((BASE / "core_conclusions.json").read_text(encoding="utf-8"))[
        _sha(CORE_SYSTEM, "ollama:" + sj.MODEL, pair["question"], pair["reference"])]
    return {"core": c["core"], "condition": c["condition"]}


if mode == "generate":
    from legal_rag.llm import Message, OllamaChatModel
    chat = OllamaChatModel(model=GEN_MODEL, base_url="http://localhost:11434", timeout=240.0, num_ctx=4096)
    run.mkdir(parents=True, exist_ok=False)
    with open(run / "hyde.jsonl", "w", encoding="utf-8") as fh:
        for key, it in items.items():
            started = time.perf_counter()
            text = chat.generate([Message(role="system", content=HYDE_SYSTEM), Message(role="user", content=it["question"])],
                                 temperature=0.0, max_tokens=400).text.strip()
            fh.write(json.dumps({"key": key, "hyde": text, "seconds": round(time.perf_counter() - started, 2)},
                                ensure_ascii=False) + "\n")
    print("hyde for", len(items))

elif mode == "retrieve":
    from legal_rag.cli import settings_from_options
    from legal_rag.factory import build_hybrid_retriever
    retriever = build_hybrid_retriever(settings_from_options(profile="local", extra={}))
    hyde = {r["key"]: r["hyde"] for r in jl(run / "hyde.jsonl")}
    with open(run / "top5.jsonl", "w", encoding="utf-8") as fh:
        for key, it in items.items():
            queries = [*frozen[key]["search_queries"], hyde[key]]
            arms = {}
            for arm, rq in (("H", hyde[key]), ("Hq", frozen[key]["question"])):
                started = time.perf_counter()
                hits = retriever.retrieve_many(queries, DEPTH, None, rerank_query=rq)
                arms[arm] = {"seconds": round(time.perf_counter() - started, 2),
                             "hits": [h.chunk.model_dump(mode="json") for h in hits]}
            fh.write(json.dumps({"key": key, **arms}, ensure_ascii=False) + "\n")
    print("retrieved", len(items))

elif mode == "support":
    import httpx
    from legal_rag.llm import OllamaChatModel, StructuredOutputError
    chat = OllamaChatModel(model=sj.MODEL, base_url="http://localhost:11434", timeout=240.0, think=False, num_ctx=8192)
    caches = [BASE / "support_cache.jsonl", HERE / "runs/dev-diag/support_cache.jsonl", run / "support_cache.jsonl"]
    done = {r["cache_key"] for p in caches for r in jl(p) if r["status"] == "ok"}
    n = 0
    with open(run / "support_cache.jsonl", "a", encoding="utf-8") as fh:
        for r in jl(run / "top5.jsonl"):
            key, core = r["key"], core_of(r["key"])
            for arm in ("H", "Hq"):
                for chunk in r[arm]["hits"]:
                    ck = sj.cache_key(core, chunk["text"][:CUT])
                    if ck in done:
                        continue
                    row = {"cache_key": ck, "key": key, "chunk_id": chunk["id"]}
                    try:
                        row.update(status="ok", **sj.judge_chunk(chat, items[key]["question"], core, chunk["text"][:CUT]))
                        done.add(ck)
                    except (httpx.HTTPError, StructuredOutputError, ValueError) as error:
                        row.update(status="error", error=str(error)[:200])
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    n += 1
    print("judged", n)

elif mode == "score":
    caches = [BASE / "support_cache.jsonl", HERE / "runs/dev-diag/support_cache.jsonl", run / "support_cache.jsonl"]
    rows_all = [r for p in caches for r in jl(p)]
    verdicts = {r["cache_key"]: r["verdict"] for r in rows_all if r["status"] == "ok"}
    failed = {r["cache_key"] for r in rows_all if r["status"] == "error"} - set(verdicts)
    top = {r["key"]: r for r in jl(run / "top5.jsonl")}
    diag = json.loads((HERE / "runs/dev-diag/diag.json").read_text(encoding="utf-8"))["rows"]

    def sup(core: dict, chunks: list[dict]) -> bool:
        cks = [sj.cache_key(core, c["text"][:CUT]) for c in chunks]
        if any(ck not in verdicts and ck not in failed for ck in cks):
            raise SystemExit("unjudged chunk; run support")
        return any(verdicts.get(ck) == "states" for ck in cks)

    rows = {}
    for key, it in items.items():
        core = core_of(key)
        base = [h["chunk"] for h in frozen[key]["hits"][:DEPTH]]
        row = {"base": sup(core, base), "gold_base": any(c["document_id"] == it["doc_id"] for c in base),
               "diag_class": diag.get(key, {}).get("class", "OK")}
        for arm in ("H", "Hq"):
            chunks = top[key][arm]["hits"]
            row[arm] = sup(core, chunks)
            row["gold_" + arm] = any(c["document_id"] == it["doc_id"] for c in chunks)
        rows[key] = row
    n = len(rows)

    def compare(arm: str) -> dict:
        gained = sum(r[arm] and not r["base"] for r in rows.values())
        lost = sum(r["base"] and not r[arm] for r in rows.values())
        m = gained + lost
        p = sum(math.comb(m, i) for i in range(gained, m + 1)) / 2 ** m if m else 1.0
        by_class = {}
        for r in rows.values():
            c = by_class.setdefault(r["diag_class"], [0, 0])
            c[0] += r[arm]
            c[1] += 1
        return {"supported@5": f"{sum(r[arm] for r in rows.values())}/{n}",
                "delta": round((sum(r[arm] for r in rows.values()) - sum(r["base"] for r in rows.values())) / n, 3),
                "gained": gained, "lost": lost, "sign_p_one_sided": round(p, 4),
                "gold_doc@5": sum(r["gold_" + arm] for r in rows.values()),
                "by_diag_class": {k: f"{a}/{b}" for k, (a, b) in sorted(by_class.items())}}

    h = compare("H")
    gates = {"1_delta>=0.08": h["delta"] >= 0.08,
             "2_sign_p<0.05": h["gained"] > h["lost"] and h["sign_p_one_sided"] < 0.05,
             "3_lost<=3": h["lost"] <= 3}
    hy = jl(run / "hyde.jsonl")
    report = {"n": n, "base_supported@5": f"{sum(r['base'] for r in rows.values())}/{n}",
              "base_gold_doc@5": sum(r["gold_base"] for r in rows.values()),
              "H": h, "Hq_report_only": compare("Hq"), "gates": gates,
              "verdict": "PASS" if all(gates.values()) else "FAIL", "judge_errors": len(failed),
              "hyde_seconds_mean": round(sum(r["seconds"] for r in hy) / len(hy), 2),
              "hyde_chars_mean": round(sum(len(r["hyde"]) for r in hy) / len(hy)),
              "retrieve_seconds_mean_H": round(sum(t["H"]["seconds"] for t in top.values()) / n, 2), "rows": rows}
    (run / "hyde.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=1))
