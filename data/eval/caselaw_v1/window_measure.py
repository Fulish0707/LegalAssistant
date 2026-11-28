"""PLAN_QUERY_WINDOW: does a question-matched 1,500-char window of each evidence chunk raise supported@5?

Uses the frozen dev retrieval of runs/dev-baseline and the reference cores already extracted there.
usage (repo root):
  .venv/bin/python data/eval/caselaw_v1/window_measure.py windows RUN   -> RUN/windows.jsonl (reranker, GPU)
  .venv/bin/python data/eval/caselaw_v1/window_measure.py support RUN   -> RUN/support_cache.jsonl (qwen3:8b, resumable)
  .venv/bin/python data/eval/caselaw_v1/window_measure.py score RUN     -> RUN/window.json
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


def head(text: str) -> str:
    return text[:CUT]


if mode == "windows":
    from legal_rag.cli import settings_from_options
    from legal_rag.factory import build_reranker
    from legal_rag.rag.context import query_window
    settings = settings_from_options(profile="local", extra={})
    reranker = build_reranker(settings)
    run.mkdir(parents=True, exist_ok=False)
    with open(run / "windows.jsonl", "w", encoding="utf-8") as fh:
        for key, it in items.items():
            started = time.perf_counter()
            rows = []
            for hit in frozen[key]["hits"][:DEPTH]:
                text = hit["chunk"]["text"]
                win = query_window(text, it["question"], reranker.score, CUT)
                rows.append({"chunk_id": hit["chunk"]["id"], "long": len(text) > CUT,
                             "window": win.strip("…") if len(text) > CUT else text})
            fh.write(json.dumps({"key": key, "seconds": round(time.perf_counter() - started, 2), "hits": rows},
                                ensure_ascii=False) + "\n")
    print("windows for", len(items), "questions")

elif mode == "support":
    import httpx
    from legal_rag.llm import OllamaChatModel, StructuredOutputError
    chat = OllamaChatModel(model=sj.MODEL, base_url="http://localhost:11434", timeout=240.0, think=False, num_ctx=8192)
    # Head-view judgments for these exact (core, text) pairs are already in the baseline cache.
    done = {r["cache_key"] for r in jl(BASE / "support_cache.jsonl") + jl(run / "support_cache.jsonl") if r["status"] == "ok"}
    n = 0
    with open(run / "support_cache.jsonl", "a", encoding="utf-8") as fh:
        for w in jl(run / "windows.jsonl"):
            key, core = w["key"], core_of(w["key"])
            for h in w["hits"]:
                ck = sj.cache_key(core, h["window"])
                if ck in done:
                    continue
                row = {"cache_key": ck, "key": key, "chunk_id": h["chunk_id"]}
                try:
                    row.update(status="ok", **sj.judge_chunk(chat, items[key]["question"], core, h["window"]))
                    done.add(ck)
                except (httpx.HTTPError, StructuredOutputError, ValueError) as error:
                    row.update(status="error", error=str(error)[:200])
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
    print("judged", n)

elif mode == "score":
    cache = jl(BASE / "support_cache.jsonl") + jl(run / "support_cache.jsonl")
    verdicts = {r["cache_key"]: r["verdict"] for r in cache if r["status"] == "ok"}
    windows = {w["key"]: w for w in jl(run / "windows.jsonl")}
    rows, missing = {}, 0
    for key, it in items.items():
        core, q40 = core_of(key), sq(it["quote"])[:40]
        hits = frozen[key]["hits"][:DEPTH]
        wins = windows[key]["hits"]

        def sup(texts: list[str]) -> bool:
            unjudged = [t for t in texts if sj.cache_key(core, t) not in verdicts]
            if unjudged:
                raise SystemExit(f"{key}: {len(unjudged)} texts not judged; run support")
            return any(verdicts[sj.cache_key(core, t)] == "states" for t in texts)
        heads = [head(h["chunk"]["text"]) for h in hits]
        wtexts = [w["window"] for w in wins]
        gold = [h["chunk"]["document_id"] == it["doc_id"] for h in hits]
        rows[key] = {"sup_head": sup(heads), "sup_window": sup(wtexts),
                     "quote_head": any(g and q40 in sq(t) for g, t in zip(gold, heads)),
                     "quote_window": any(g and q40 in sq(t) for g, t in zip(gold, wtexts)),
                     "long_chunks": sum(w["long"] for w in wins),
                     "changed": sum(w["long"] and w["window"] != head(h["chunk"]["text"]) for w, h in zip(wins, hits))}
    n = len(rows)
    count = lambda m: sum(r[m] for r in rows.values())  # noqa: E731
    gained = sum(r["sup_window"] and not r["sup_head"] for r in rows.values())
    lost = sum(r["sup_head"] and not r["sup_window"] for r in rows.values())
    p = sum(math.comb(gained + lost, i) for i in range(gained, gained + lost + 1)) / 2 ** (gained + lost) if gained + lost else 1.0
    delta = (count("sup_window") - count("sup_head")) / n
    gates = {"1_delta>=0.05": delta >= 0.05, "2_sign_p<0.05": gained > lost and p < 0.05,
             "3_quote_seen_drop<=1": count("quote_window") >= count("quote_head") - 1}
    secs = [w["seconds"] for w in windows.values()]
    report = {"n": n, "supported@5_head": f"{count('sup_head')}/{n}", "supported@5_window": f"{count('sup_window')}/{n}",
              "delta": round(delta, 3), "gained": gained, "lost": lost, "sign_p_one_sided": round(p, 4),
              "quote_seen_head": count("quote_head"), "quote_seen_window": count("quote_window"),
              "long_chunks_in_top5": count("long_chunks"), "windows_moved": count("changed"),
              "window_seconds_mean": round(sum(secs) / len(secs), 2), "window_seconds_max": max(secs),
              "gates": gates, "verdict": "PASS" if all(gates.values()) else "FAIL", "missing": missing, "rows": rows}
    (run / "window.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=1))
