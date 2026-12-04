"""Property-based tests for TTLLRUCache capacity/recency bounds and Orchestrator cache key isolation."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from legal_rag.cache import TTLLRUCache
from legal_rag.config import Settings
from legal_rag.rag.orchestrator import Orchestrator
from legal_rag.schemas import Chunk, ChunkMetadata, DocumentType, UserDocument


def _pin(cid: str) -> Chunk:
    return Chunk(
        id=cid,
        document_id=cid,
        document_type=DocumentType.statute,
        path=cid,
        order=0,
        text="본문",
        title="제목",
        metadata=ChunkMetadata(dataset="ds", corpus_version="v1"),
    )


@settings(max_examples=75, deadline=None)
@given(
    max_entries=st.integers(min_value=1, max_value=12),
    ops=st.lists(
        st.tuples(st.booleans(), st.integers(min_value=0, max_value=20), st.integers(min_value=0, max_value=100)),
        max_size=40,
    ),
)
def test_prop_ttl_lru_cache_never_exceeds_max_entries(max_entries: int, ops: list[tuple[bool, int, int]]):
    cache: TTLLRUCache[int, int] = TTLLRUCache(max_entries, 1000.0, clock=lambda: 0.0)
    for is_set, key, val in ops:
        if is_set:
            cache.set(key, val)
        else:
            cache.get(key)
        assert cache.stats().size <= max_entries


@settings(max_examples=75, deadline=None)
@given(
    words=st.lists(st.text(alphabet="가나다라마바사전세보증금", min_size=1, max_size=6), min_size=1, max_size=5),
    sp1=st.sampled_from([" ", "  ", "\t", "\n"]),
    sp2=st.sampled_from([" ", "   "]),
    doc_a=st.text(min_size=1, max_size=30),
    doc_b=st.text(min_size=1, max_size=30),
    pin_a=st.text(alphabet="abc123", min_size=1, max_size=8),
    pin_b=st.text(alphabet="abc123", min_size=1, max_size=8),
)
def test_prop_response_cache_key_isolates_docs_and_pins_while_normalizing_spaces(
    words: list[str], sp1: str, sp2: str, doc_a: str, doc_b: str, pin_a: str, pin_b: str
):
    """INV-CACHE-1: whitespace variations share keys; distinct doc texts or pinned chunk ids never collide."""
    settings_obj = Settings()
    q1 = sp1 + sp1.join(words) + sp1
    q2 = sp2.join(words)
    k1 = Orchestrator._response_cache_key(q1, settings=settings_obj, model_name="m1", user_documents=[], pinned=[])
    k2 = Orchestrator._response_cache_key(q2, settings=settings_obj, model_name="m1", user_documents=[], pinned=[])
    assert k1 == k2

    if doc_a != doc_b:
        kd1 = Orchestrator._response_cache_key(
            q1,
            settings=settings_obj,
            model_name="m1",
            user_documents=[UserDocument(name="계약서.txt", text=doc_a)],
            pinned=[],
        )
        kd2 = Orchestrator._response_cache_key(
            q1,
            settings=settings_obj,
            model_name="m1",
            user_documents=[UserDocument(name="계약서.txt", text=doc_b)],
            pinned=[],
        )
        assert kd1 != kd2

    if pin_a != pin_b:
        kp1 = Orchestrator._response_cache_key(q1, settings=settings_obj, model_name="m1", user_documents=[], pinned=[_pin(pin_a)])
        kp2 = Orchestrator._response_cache_key(q1, settings=settings_obj, model_name="m1", user_documents=[], pinned=[_pin(pin_b)])
        assert kp1 != kp2
