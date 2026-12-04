"""Unit tests for TTLLRUCache, HybridRetriever retrieval cache, CrossEncoder deduplication, and Orchestrator response cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from legal_rag.cache import CacheStats, TTLLRUCache
from legal_rag.config import Settings
from legal_rag.llm import FakeChatModel
from legal_rag.rag.conversation import InMemoryConversationStore
from legal_rag.rag.orchestrator import Orchestrator
from legal_rag.reranking import NoopReranker
from legal_rag.reranking.cross_encoder import CrossEncoderReranker
from legal_rag.retrieval.fusion import RRFFuser
from legal_rag.retrieval.hybrid import HybridRetriever
from legal_rag.schemas import (
    Chunk,
    ChunkMetadata,
    Citation,
    CitationKind,
    Confidence,
    DocumentType,
    LegalAnswer,
    QueryAnalysis,
    RetrievalFilters,
    ScoredChunk,
    UserDocument,
)
from legal_rag.verification import VerificationPolicy, Verifier


def _chunk(cid: str, *, text: str = "주택임대차보호법 제3조의3 임차권등기명령 근거", doc_id: str = "d1") -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(
            id=cid,
            document_id=doc_id,
            document_type=DocumentType.statute,
            path=cid,
            order=0,
            text=text,
            title="주택임대차보호법",
            metadata=ChunkMetadata(dataset="statute", corpus_version="statute-api-full-v1", law_name="주택임대차보호법", article="제3조의3"),
        ),
        score=0.9,
        retriever="dense",
    )


def _grounded_answer(source_id: str = "S1", ref: str = "주택임대차보호법 제3조의3", **overrides) -> LegalAnswer:
    base = dict(
        summary="임차권등기명령을 신청할 수 있습니다.",
        legal_issues=["보증금 반환"],
        analysis=f"{ref}에 따라 임차권등기명령을 신청할 수 있습니다.",
        possible_actions=["관할 법원에 임차권등기명령 신청"],
        additional_information_needed=[],
        citations=[Citation(source_id=source_id, kind=CitationKind.statute, reference=ref)],
        uncertainty="",
        confidence=Confidence.high,
    )
    base.update(overrides)
    return LegalAnswer(**base)


def test_ttl_lru_cache_eviction_expiration_and_disabled():
    disabled: TTLLRUCache[str, int] = TTLLRUCache(0, 60.0)
    assert not disabled.enabled
    disabled.set("a", 1)
    assert disabled.get("a") is None
    assert disabled.stats() == CacheStats(hits=0, misses=0, evictions=0, size=0)

    now = [100.0]
    cache: TTLLRUCache[str, int] = TTLLRUCache(2, 10.0, clock=lambda: now[0])
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # promotes "a" to MRU
    cache.set("c", 3)  # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    now[0] += 10.0
    assert cache.get("a") is None  # expired cleanly
    stats = cache.stats()
    assert stats.hits == 3 and stats.misses == 2 and stats.evictions == 2


def test_ttl_lru_cache_thread_safety():
    cache: TTLLRUCache[int, int] = TTLLRUCache(32, 60.0)

    def worker(offset: int) -> None:
        for i in range(200):
            key = (offset + i) % 50
            cache.set(key, key * 2)
            cache.get(key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert cache.stats().size <= 32


def test_hybrid_retriever_caches_identical_queries_and_preserves_trace():
    calls = 0

    class CountingLeg:
        name = "corp:dense"

        def retrieve(self, query: str, k: int, filters: RetrievalFilters | None = None) -> list[ScoredChunk]:
            nonlocal calls
            calls += 1
            return [_chunk("c1"), _chunk("c2", text="민법 제750조 본문", doc_id="d2")]

    retriever = HybridRetriever(
        [CountingLeg()],
        RRFFuser(),
        NoopReranker(),
        k_leg=5,
        k_fused=10,
        cache_max_entries=16,
        cache_ttl_seconds=60.0,
    )
    first = retriever.retrieve_many(["전세 보증금"], k=2, rerank_query="전세 보증금")
    first_trace = dict(retriever.last_trace)
    second = retriever.retrieve_many(["전세 보증금"], k=2, rerank_query="전세 보증금")
    assert calls == 1
    assert [(h.chunk.id, h.score) for h in second] == [(h.chunk.id, h.score) for h in first]
    assert retriever.last_trace == first_trace
    assert retriever.cache_stats().hits == 1

    # Different filter / k / rerank_query misses cache
    retriever.retrieve_many(["전세 보증금"], k=1, rerank_query="전세 보증금")
    retriever.retrieve_many(["전세 보증금"], k=2, filters=RetrievalFilters(law_name="민법"), rerank_query="전세 보증금")
    assert calls == 3


def test_cross_encoder_reranker_deduplicates_identical_texts():
    seen_pairs: list[tuple[str, str]] = []

    class FakeEncoder:
        def predict(self, pairs, **kwargs):
            seen_pairs.extend(pairs)
            return [0.2 if "dup" in text else 0.9 for _, text in pairs]

    reranker = CrossEncoderReranker("fake-model", loader=lambda *a, **k: FakeEncoder())
    candidates = [
        _chunk("c1", text="dup text"),
        _chunk("c2", text="unique winning text", doc_id="d2"),
        _chunk("c3", text="dup text", doc_id="d3"),
    ]
    out = reranker.rerank("질문", candidates, k=3)
    assert len(seen_pairs) == 2
    assert [h.chunk.id for h in out] == ["c2", "c1", "c3"]


class _StaticRetriever:
    name = "static"

    def __init__(self) -> None:
        self.calls = 0
        self.last_trace = {"static": [("c1", 0.9)]}

    def retrieve(self, query: str, k: int, filters: RetrievalFilters | None = None) -> list[ScoredChunk]:
        self.calls += 1
        return [_chunk("c1")]


def _build_cached_orchestrator(model: FakeChatModel, retriever: _StaticRetriever) -> tuple[Orchestrator, InMemoryConversationStore]:
    settings = Settings().model_copy(
        update={
            "rag": Settings().rag.model_copy(
                update={"response_cache_max_entries": 16, "response_cache_ttl_seconds": 60.0}
            )
        }
    )
    store = InMemoryConversationStore()
    orch = Orchestrator.from_components(
        settings=settings,
        retriever=retriever,
        model=model,
        store=store,
        verifier=Verifier(),
        policy=VerificationPolicy(max_regenerations=1),
    )
    return orch, store


def test_orchestrator_response_cache_hit_isolation_and_history_persistence():
    retriever = _StaticRetriever()
    # Second request only allowed if cache misses (e.g. different doc, follow-up turn, or pilot turn)
    model = FakeChatModel(
        {
            "QueryAnalysis": [
                QueryAnalysis(needs_more_info=False),
                QueryAnalysis(needs_more_info=False),
                QueryAnalysis(needs_more_info=False),
            ],
            "LegalAnswer": [
                _grounded_answer(),
                _grounded_answer(),
                _grounded_answer(),
            ],
        }
    )
    orch, store = _build_cached_orchestrator(model, retriever)

    drafts: list[str] = []
    r1 = orch.handle("전세 보증금  돌려받기", conversation_id="conv-1")
    r2 = orch.handle("전세  보증금 돌려받기", conversation_id="conv-2", on_draft=lambda t: drafts.append(t))
    assert r1.kind == "answer" and r2.kind == "answer"
    assert retriever.calls == 1
    assert orch.cache_stats().hits == 1
    assert r2.trace.policy_action == "cache_hit"
    assert drafts == [r1.answer.analysis]
    # History in conv-2 still persisted both user and assistant turns
    conv2_turns = store.get("conv-2").turns
    assert [t.role for t in conv2_turns] == ["user", "assistant"]

    # Different user document invalidates cache key
    doc = UserDocument(name="계약서.txt", text="보증금 1억원")
    orch.handle("전세 보증금 돌려받기", conversation_id="conv-3", user_documents=[doc])
    assert retriever.calls == 2

    # Multi-turn follow-up on conv-2 bypasses single-turn cache even with same text
    orch.handle("전세 보증금 돌려받기", conversation_id="conv-2")
    assert retriever.calls == 3


def test_orchestrator_never_caches_unverified_stripped_or_clarify_turns():
    retriever = _StaticRetriever()
    model = FakeChatModel(
        {
            "QueryAnalysis": [
                QueryAnalysis(needs_more_info=True, missing_facts=["계약 종료일"]),
                QueryAnalysis(needs_more_info=False),
            ],
            "LegalAnswer": [
                # Ungrounded law citation -> triggers regeneration then strip (or fail)
                _grounded_answer(source_id="S1", ref="형법 제999조", analysis="형법 제999조에 따릅니다. 일반 설명."),
                _grounded_answer(source_id="S1", ref="형법 제999조", analysis="형법 제999조에 따릅니다. 일반 설명."),
            ],
        }
    )
    orch, _ = _build_cached_orchestrator(model, retriever)

    r_clarify = orch.handle("보증금 돌려받기", conversation_id="c-clarify")
    assert r_clarify.kind == "clarification"
    assert orch.cache_stats().size == 0

    r_strip = orch.handle("다른 질문입니다", conversation_id="c-strip")
    assert r_strip.kind == "answer"
    assert orch.cache_stats().size == 0
