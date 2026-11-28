"""PLAN_DIAG_RANK: why 27 dev questions get no supporting chunk in the top 5.

usage (repo root, .env loaded):
  .venv/bin/python data/eval/caselaw_v1/diag_rank.py retrieve RUN  -> RUN/top100.jsonl
  .venv/bin/python data/eval/caselaw_v1/diag_rank.py support RUN   -> RUN/support_cache.jsonl (qwen3:8b, resumable)
  .venv/bin/python data/eval/caselaw_v1/diag_rank.py score RUN     -> RUN/diag.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "runs/dev-baseline"
sys.path.insert(0, str(HERE.parent / "retrieval_support"))
import support_judge as sj  # noqa: E402

CUT, DATASET = 1500, "caselaw-v1-dev"
mode, run = sys.argv[1], Path(sys.argv[2])
sq = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []


items = {f"{DATASET}:{it['wid']}": it for it in jl(HERE / "dev.jsonl")}
frozen = {r["key"]: r for r in jl(BASE / "frozen.jsonl")}
pairs = {r["key"]: r for r in jl(BASE / "answer_pairs.jsonl")}
base_rows = json.loads((BASE / "measure.json").read_text(encoding="utf-8"))["rows"]
targets = [k for k in items if not base_rows[k]["sup_cut"]]


def core_of(key: str) -> dict:
    from legal_rag.evaluation.answers.answer_judge_core import CORE_SYSTEM, _sha
    pair = pairs[key]
    c = json.loads((BASE / "core_conclusions.json").read_text(encoding="utf-8"))[
        _sha(CORE_SYSTEM, "ollama:" + sj.MODEL, pair["question"], pair["reference"])]
    return {"core": c["core"], "condition": c["condition"]}


if mode == "retrieve":
    from legal_rag.cli import settings_from_options
    from legal_rag.factory import build_hybrid_retriever
    settings = settings_from_options(profile="local", extra={"rag": {"allow_clarification": False}})
    retriever = build_hybrid_retriever(settings)
    run.mkdir(parents=True, exist_ok=False)
    same = 0
    with open(run / "top100.jsonl", "w", encoding="utf-8") as fh:
        for key in items:
            r = frozen[key]
            hits = retriever.retrieve_many(list(r["search_queries"]), 100, None, rerank_query=r["question"])
            ids = [h.chunk.id for h in hits]
            eq = ids[:5] == [h["chunk"]["id"] for h in r["hits"][:5]]
            same += eq
            fh.write(json.dumps({"key": key, "same_top5_as_frozen": eq,
                                 "hits": [{"chunk": h.chunk.model_dump(mode="json"), "score": h.score} for h in hits]},
                                ensure_ascii=False) + "\n")
    print(f"top-5 equal to frozen: {same}/{len(items)}")

elif mode == "support":
    import httpx
    from legal_rag.llm import OllamaChatModel, StructuredOutputError
    chat = OllamaChatModel(model=sj.MODEL, base_url="http://localhost:11434", timeout=240.0, think=False, num_ctx=8192)
    done = {r["cache_key"] for r in jl(BASE / "support_cache.jsonl") + jl(run / "support_cache.jsonl") if r["status"] == "ok"}
    top = {r["key"]: r for r in jl(run / "top100.jsonl")}
    n = 0
    with open(run / "support_cache.jsonl", "a", encoding="utf-8") as fh:
        for key in targets:
            core = core_of(key)
            for hit in top[key]["hits"][5:20]:
                text = hit["chunk"]["text"]
                for shown in dict.fromkeys([text[:CUT], text]):
                    ck = sj.cache_key(core, shown)
                    if ck in done:
                        continue
                    row = {"cache_key": ck, "key": key, "chunk_id": hit["chunk"]["id"]}
                    try:
                        row.update(status="ok", **sj.judge_chunk(chat, items[key]["question"], core, shown))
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
    failed = {r["cache_key"] for r in cache if r["status"] == "error"} - set(verdicts)
    top = {r["key"]: r for r in jl(run / "top100.jsonl")}

    def states(core: dict, text: str) -> bool:
        ck = sj.cache_key(core, text)
        if ck not in verdicts and ck not in failed:
            raise SystemExit("unjudged chunk; run support")
        return verdicts.get(ck) == "states"

    def band(rank: int | None) -> str:
        return "none" if rank is None else "1-5" if rank <= 5 else "6-20" if rank <= 20 else "21-100"

    cls, rows = Counter(), {}
    gold_band, quote_band, quote_offset, roles = Counter(), Counter(), Counter(), Counter()
    for key, it in items.items():
        hits = top[key]["hits"]
        q40 = sq(it["quote"])[:40]
        gold_rank = next((i for i, h in enumerate(hits, 1) if h["chunk"]["document_id"] == it["doc_id"]), None)
        quote_rank = next((i for i, h in enumerate(hits, 1)
                           if h["chunk"]["document_id"] == it["doc_id"] and q40 in sq(h["chunk"]["text"])), None)
        gold_band[band(gold_rank)] += 1
        quote_band[band(quote_rank)] += 1
        if quote_rank:
            text = hits[quote_rank - 1]["chunk"]["text"]
            pos = sq(text).find(q40)
            quote_offset["head" if len(sq(text[:CUT])) > pos + len(q40) else "beyond_1500"] += 1
        for h in frozen[key]["hits"][:5]:
            roles[h["chunk"]["metadata"].get("section_role", "unknown")] += 1
        if key not in targets:
            continue
        core = core_of(key)
        if base_rows[key]["sup_full"]:
            c = "CUT"
        elif any(states(core, h["chunk"]["text"][:CUT]) or states(core, h["chunk"]["text"]) for h in hits[5:20]):
            c = "RANK"
        elif gold_rank is not None:
            c = "DEEP"
        else:
            c = "MISS"
        cls[c] += 1
        rows[key] = {"class": c, "gold_rank": gold_rank, "quote_rank": quote_rank, "corpus": it["corpus"]}
    order = ["RANK", "CUT", "DEEP", "MISS"]
    nxt = max(order, key=lambda c: (cls[c], -order.index(c)))
    report = {"targets": len(targets), "classes": {c: cls[c] for c in order}, "next_direction": nxt,
              "same_top5_as_frozen": sum(r["same_top5_as_frozen"] for r in top.values()),
              "gold_doc_rank": dict(gold_band), "quote_chunk_rank": dict(quote_band), "quote_offset": dict(quote_offset),
              "top5_section_roles": dict(roles), "judge_errors": len(failed),
              "by_corpus": {c: dict(Counter(r["class"] for r in rows.values() if r["corpus"] == c))
                            for c in sorted({r["corpus"] for r in rows.values()})}, "rows": rows}
    (run / "diag.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=1))
