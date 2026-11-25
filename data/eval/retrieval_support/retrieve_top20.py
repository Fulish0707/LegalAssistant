"""PLAN2 step 1: retrieve the top 20 for the 274 frozen questions with the served settings and the frozen search queries.

usage (repo root, .env loaded): .venv/bin/python data/eval/retrieval_support/retrieve_top20.py OUT.jsonl
Resumable: questions already in OUT are skipped. Prints how many top-5 lists equal the frozen ones.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
FT = ROOT / "data/eval/reports/chat_pipeline/final-test-2026-10-06"
DEPTH = 20

from legal_rag.cli import settings_from_options  # noqa: E402
from legal_rag.factory import build_hybrid_retriever  # noqa: E402

out = Path(sys.argv[1])
done = {(r["set"], r["key"]) for r in map(json.loads, open(out, encoding="utf-8"))} if out.exists() else set()
settings = settings_from_options(profile="local", extra={"rag": {"allow_clarification": False}})
retriever = build_hybrid_retriever(settings)
same5 = total = 0
with open(out, "a", encoding="utf-8") as fh:
    for s in ("formal", "everyday"):
        for r in map(json.loads, open(FT / f"{s}.frozen.jsonl", encoding="utf-8")):
            if (s, r["key"]) in done:
                continue
            hits = retriever.retrieve_many(list(r["search_queries"]), DEPTH, None, rerank_query=r["question"])
            ids = [h.chunk.id for h in hits]
            frozen5 = [h["chunk"]["id"] for h in r["hits"][:5]]
            same5 += ids[:5] == frozen5
            total += 1
            fh.write(json.dumps({"set": s, "key": r["key"], "same_top5_as_frozen": ids[:5] == frozen5,
                                 "hits": [{"chunk": h.chunk.model_dump(mode="json"), "score": h.score} for h in hits]}, ensure_ascii=False) + "\n")
            fh.flush()
print(f"retrieved {total} questions; top-5 equal to frozen: {same5}/{total}")
