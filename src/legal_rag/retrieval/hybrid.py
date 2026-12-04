"""Run every search query through every retrieval leg, fuse, then rerank."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
import json
import threading
from collections import Counter
from typing import Iterable, Protocol, Sequence

from legal_rag.cache import CacheStats, TTLLRUCache
from legal_rag.reranking import Reranker
from legal_rag.schemas import Chunk, RetrievalFilters, ScoredChunk

from .dense import DenseRetriever
from .fusion import Fuser


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int, filters: RetrievalFilters | None = None) -> list[ScoredChunk]: ...


def _can_parallelize_legs(legs: Sequence[Retriever]) -> bool:
    """Only parallelize when >1 leg and no embedded Qdrant/SQLite store restricts thread affinity."""
    if len(legs) <= 1:
        return False
    for leg in legs:
        store = getattr(leg, "store", None)
        if store is not None and not getattr(store, "_server", True):
            return False
    return True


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
        parallel_legs: bool = True,
        cache_max_entries: int = 0,
        cache_ttl_seconds: float = 600.0,
    ) -> None:
        self.legs = legs
        self.fuser = fuser
        self.reranker = reranker
        self.k_leg = k_leg
        self.k_fused = k_fused
        self.max_chunks_per_doc = max_chunks_per_doc
        self.dedup_exclude_document_types = frozenset(dedup_exclude_document_types)
        self.parallel_legs = parallel_legs
        self._trace = threading.local()
        self._cache: TTLLRUCache[str, tuple[list[ScoredChunk], dict[str, list[tuple[str, float]]]]] = TTLLRUCache(
            cache_max_entries, cache_ttl_seconds
        )

    def clear_cache(self) -> None:
        self._cache.clear()

    def cache_stats(self) -> CacheStats:
        return self._cache.stats()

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

    def _collect_legs_sequential(
        self, queries: list[str], filters: RetrievalFilters | None
    ) -> list[tuple[str, str, list[ScoredChunk]]]:
        """Run each leg sequentially and reuse query embeddings within this call."""
        query_vectors: dict[tuple[int, str], list[float]] = {}
        results: list[tuple[str, str, list[ScoredChunk]]] = []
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
                results.append((leg.name, query, hits))
        return results

    def _collect_legs_parallel(
        self, queries: list[str], filters: RetrievalFilters | None
    ) -> list[tuple[str, str, list[ScoredChunk]]]:
        """Overlap query embeddings with sparse legs and fan out Qdrant/BM25 searches concurrently."""
        if not queries:
            return []
        max_workers = min(10, max(len(self.legs) + 1, 2))
        futures: dict[tuple[int, int], Future[list[ScoredChunk]]] = {}

        # Group DenseRetriever indices by (id(embedder), query_idx) so each embedder's
        # httpx.Client runs sequentially while sparse legs start concurrently at t=0.
        embedder_order: list[tuple[int, object]] = []
        seen_embedders: set[int] = set()
        for leg in self.legs:
            if type(leg) is DenseRetriever and id(leg.embedder) not in seen_embedders:
                seen_embedders.add(id(leg.embedder))
                embedder_order.append((id(leg.embedder), leg.embedder))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for q_idx, query in enumerate(queries):
                for l_idx, leg in enumerate(self.legs):
                    if type(leg) is not DenseRetriever:
                        futures[(q_idx, l_idx)] = pool.submit(leg.retrieve, query, self.k_leg, filters)

            # Embed unique (embedder, query) strings without sharing one httpx.Client across threads,
            # dispatching dense legs as soon as each query vector arrives.
            query_vectors: dict[tuple[int, str], list[float]] = {}
            for emb_id, embedder in embedder_order:
                for q_idx, query in enumerate(queries):
                    key = (emb_id, query)
                    if key not in query_vectors:
                        query_vectors[key] = embedder.embed_query(query)
                    vec = query_vectors[key]
                    for l_idx, leg in enumerate(self.legs):
                        if type(leg) is DenseRetriever and id(leg.embedder) == emb_id:
                            futures[(q_idx, l_idx)] = pool.submit(
                                leg.retrieve_vector, vec, self.k_leg, filters
                            )

            return [
                (leg.name, query, futures[(q_idx, l_idx)].result())
                for q_idx, query in enumerate(queries)
                for l_idx, leg in enumerate(self.legs)
            ]

    def retrieve_many(self, queries: list[str], k: int, filters: RetrievalFilters | None = None, rerank_query: str | None = None) -> list[ScoredChunk]:
        cache_key = None
        if self._cache.enabled:
            cache_key = json.dumps(
                [list(queries), k, filters.model_dump(mode="json") if filters else None, rerank_query],
                ensure_ascii=False,
                sort_keys=True,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                cached_hits, cached_trace = cached
                self.last_trace = copy.deepcopy(cached_trace)
                return [hit.model_copy() for hit in cached_hits]
        self.last_trace = {}
        if self.parallel_legs and _can_parallelize_legs(self.legs):
            collected = self._collect_legs_parallel(queries, filters)
        else:
            collected = self._collect_legs_sequential(queries, filters)
        ranked_lists: list[list[ScoredChunk]] = []
        for leg_name, query, hits in collected:
            self.last_trace[f"{leg_name}:{query}"] = [(hit.chunk.id, hit.score) for hit in hits]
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
        if cache_key is not None:
            self._cache.set(cache_key, ([hit.model_copy() for hit in reranked], copy.deepcopy(self.last_trace)))
        return reranked
