"""Run every search query through every retrieval leg, fuse, then rerank."""

from __future__ import annotations

import threading
from collections import Counter
from typing import Iterable, Protocol

from legal_rag.reranking import Reranker
from legal_rag.schemas import Chunk, RetrievalFilters, ScoredChunk

from .dense import DenseRetriever
from .fusion import Fuser


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int, filters: RetrievalFilters | None = None) -> list[ScoredChunk]: ...


def _dedup_per_doc(
    hits: list[ScoredChunk],
    k: int,
    *,
    limit: int,
    exclude_types: frozenset[str],
) -> list[ScoredChunk]:
    """Keep at most ``limit`` hits per document_id, leaving excluded types uncapped."""
    if k <= 0:
        return []
    kept: list[ScoredChunk] = []
    counts: Counter[str] = Counter()
    for hit in hits:
        if hit.chunk.document_type in exclude_types:
            kept.append(hit)
        else:
            doc_id = hit.chunk.document_id
            if counts[doc_id] >= limit:
                continue
            counts[doc_id] += 1
            kept.append(hit)
        if len(kept) >= k:
            break
    return kept


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        legs: list[Retriever],
        fuser: Fuser,
        reranker: Reranker,
        *,
        k_leg: int,
        k_fused: int,
        max_chunks_per_doc: int | None = None,
        dedup_exclude_document_types: Iterable[str] = ("statute",),
    ) -> None:
        self.legs = legs
        self.fuser = fuser
        self.reranker = reranker
        self.k_leg = k_leg
        self.k_fused = k_fused
        self.max_chunks_per_doc = max_chunks_per_doc
        self.dedup_exclude_document_types = frozenset(dedup_exclude_document_types)
        self._trace = threading.local()

    @property
    def last_trace(self) -> dict[str, list[tuple[str, float]]]:
        """What this thread's last retrieve_many saw. One retriever serves concurrent requests,
        each on its own thread, and the orchestrator reads the trace on the thread that searched."""
        return getattr(self._trace, "value", {})

    @last_trace.setter
    def last_trace(self, value: dict[str, list[tuple[str, float]]]) -> None:
        self._trace.value = value

    def neighbor_chunks(self, chunk: Chunk, radius: int) -> list[Chunk]:
        """Use the hit's corpus store; the dense/sparse legs share that store."""
        version = chunk.metadata.corpus_version
        for leg in self.legs:
            if leg.name.rsplit(":", 1)[0] == version and hasattr(leg, "store"):
                return leg.store.chunks_near(chunk, radius)
        raise ValueError(f"No neighbor store for corpus {version!r}.")

    def document_text(self, chunk_id: str) -> str | None:
        """The whole document holding ``chunk_id``, rebuilt from the corpus stores (a few ms)."""
        from .document import find_document
        legs_stores = [store for leg in self.legs if (store := getattr(leg, "store", None)) is not None]
        stores = list({id(store): store for store in legs_stores}.values())  # dense and sparse share one
        found = find_document(stores, chunk_id)
        return found[1] if found else None

    def retrieve(self, query: str, k: int, filters: RetrievalFilters | None = None) -> list[ScoredChunk]:
        return self.retrieve_many([query], k, filters)

    def retrieve_many(self, queries: list[str], k: int, filters: RetrievalFilters | None = None, rerank_query: str | None = None) -> list[ScoredChunk]:
        self.last_trace = {}
        ranked_lists: list[list[ScoredChunk]] = []
        # All corpora built by the factory share an embedder. Reuse its query vector
        # within this call only; other requests and other embedders remain independent.
        query_vectors: dict[tuple[int, str], list[float]] = {}
        for query in queries:
            for leg in self.legs:
                # A custom subclass may override retrieve(); keep its own behavior.
                if type(leg) is DenseRetriever:
                    key = (id(leg.embedder), query)
                    if key not in query_vectors:
                        query_vectors[key] = leg.embedder.embed_query(query)
                    hits = leg.retrieve_vector(query_vectors[key], self.k_leg, filters)
                else:
                    hits = leg.retrieve(query, self.k_leg, filters)
                self.last_trace[f"{leg.name}:{query}"] = [(hit.chunk.id, hit.score) for hit in hits]
                ranked_lists.append(hits)
        fused = self.fuser.fuse(ranked_lists, self.k_fused)
        self.last_trace["fused"] = [(hit.chunk.id, hit.score) for hit in fused]
        rq = rerank_query or (queries[0] if queries else "")
        if self.max_chunks_per_doc is None:
            reranked = self.reranker.rerank(rq, fused, k)
        else:
            reranked_all = self.reranker.rerank(rq, fused, len(fused))
            reranked = _dedup_per_doc(
                reranked_all,
                k,
                limit=self.max_chunks_per_doc,
                exclude_types=self.dedup_exclude_document_types,
            )
        self.last_trace["reranked"] = [(hit.chunk.id, hit.score) for hit in reranked]
        return reranked
