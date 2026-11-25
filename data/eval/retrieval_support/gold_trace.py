"""PLAN3 steps 1-2: gold-document chunks and where they sit in retrieval, for the questions with no support in the top 20.

usage (repo root, .env loaded): .venv/bin/python data/eval/retrieval_support/gold_trace.py OUT.jsonl
Each row: set, key, gold, hits (the gold chunks, for support_judge.py --hits OUT --depth 999), trace, oracle.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402
from legal_rag.cli import settings_from_options  # noqa: E402
from legal_rag.factory import build_hybrid_retriever  # noqa: E402
from qdrant_client import models  # noqa: E402

FT = ROOT / "data/eval/reports/chat_pipeline/final-test-2026-10-06"
ITEMS = ROOT / "data/eval/reports/chat_pipeline/testset-cleanup-2026-10-06/items.jsonl"
POOL = 100


def unsupported(top20: Path) -> list[tuple[str, str]]:
    verdicts = {r["cache_key"]: r["verdict"] for r in sj.jl(sj.CACHE) if r["status"] == "ok"}
    core = sj.cores()
    out = []
    for item, hs in sj.load_hits(str(top20)).items():
        vs = [verdicts[sj.cache_key(core[item], h["chunk"]["text"][:sj.CUT])] for h in hs[:20]]
        if "states" not in vs:
            out.append(item)
    return sorted(out)


def trace(retriever, queries: list[str], question: str, gold_ids: set[str]) -> dict:
    reranked = retriever.retrieve_many(queries, POOL, None, rerank_query=question)
    t = retriever.last_trace
    fused = [cid for cid, _ in t["fused"]]
    rr = [h.chunk.id for h in reranked]
    legs = {cid: sorted({name.split(":", 2)[0] + ":" + name.split(":", 2)[1] for name, hits in t.items()
                         if name not in ("fused", "reranked") and cid in {c for c, _ in hits}}) for cid in gold_ids}
    return {cid: {"fused": fused.index(cid) + 1 if cid in fused else None,
                  "rerank": rr.index(cid) + 1 if cid in rr else None, "legs": legs[cid]} for cid in gold_ids}


def main() -> None:
    out = Path(sys.argv[1])
    targets = unsupported(HERE / "runs/top20.jsonl")
    print(f"{len(targets)} questions without support in the top 20")
    gold = {}
    for r in sj.jl(ITEMS):
        gold.setdefault(r["key"], r["gold"][0])
    frozen = {(s, r["key"]): r for s in ("formal", "everyday") for r in sj.jl(FT / f"{s}.frozen.jsonl")}
    pairs = {(s, r["key"]): r for s in ("formal", "everyday") for r in sj.jl(sj.EA / "runs" / s / "answer_pairs.jsonl")}
    settings = settings_from_options(profile="local", extra={"rag": {"allow_clarification": False}})
    retriever = build_hybrid_retriever(settings)
    stores = list({id(s): s for leg in retriever.legs if (s := getattr(leg, "store", None)) is not None}.values())
    with open(out, "w", encoding="utf-8") as fh:
        for item in targets:
            doc = gold[item[1]]
            chunks = []
            for store in stores:
                chunks += store._all(models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc))]))
            ids = {c.id for c in chunks}
            f = frozen[item]
            row = {"set": item[0], "key": item[1], "gold": doc,
                   "hits": [{"chunk": c.model_dump(mode="json")} for c in chunks],
                   "trace": trace(retriever, list(f["search_queries"]), f["question"], ids) if ids else {},
                   "oracle": trace(retriever, [pairs[item]["reference"]], f["question"], ids) if ids else {}}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(item[1], doc, len(chunks), "chunks")


if __name__ == "__main__":
    main()
