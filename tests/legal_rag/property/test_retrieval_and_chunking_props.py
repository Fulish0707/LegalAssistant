"""Property-based tests for imported structural chunking, RRF fusion, per-doc dedup, and parallel retriever parity."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from legal_rag.chunking.imported import ChunkingOptions, chunk_imported_document
from legal_rag.reranking import NoopReranker
from legal_rag.retrieval.fusion import RRFFuser
from legal_rag.retrieval.hybrid import HybridRetriever, _dedup_per_doc
from legal_rag.schemas import Chunk, ChunkMetadata, DocumentType, RetrievalFilters, ScoredChunk
from legal_rag.schemas.documents import ImportedDocument, SourceRef


def _make_chunk(
    cid: str,
    *,
    doc_id: str = "d1",
    doc_type: DocumentType = DocumentType.judgment,
    score: float = 1.0,
    retriever: str = "leg0",
) -> ScoredChunk:
    chunk = Chunk(
        id=cid,
        document_id=doc_id,
        document_type=doc_type,
        path=cid,
        order=0,
        text=f"text for {cid}",
        title="제목",
        metadata=ChunkMetadata(dataset="ds", corpus_version="v2"),
    )
    return ScoredChunk(chunk=chunk, score=score, retriever=retriever)


@settings(max_examples=75, deadline=None)
@given(
    paragraphs=st.lists(
        st.text(alphabet="가나다라마바사아자차카타파하 .,\n12345제조항", min_size=10, max_size=400),
        min_size=1,
        max_size=12,
    ),
    doc_type=st.sampled_from([DocumentType.judgment, DocumentType.decision, DocumentType.constitutional_decision]),
    use_headings=st.booleans(),
)
def test_prop_chunk_imported_bounds_ids_and_order(
    paragraphs: list[str], doc_type: DocumentType, use_headings: bool
):
    """Traces fc83262 & ee94679: chunks never exceed max_chars, have unique IDs, and contiguous 0..n-1 order."""
    if use_headings:
        lines = ["주문\n원고의 청구를 기각한다.", "이유"]
        for idx, p in enumerate(paragraphs, start=1):
            lines.append(f"{idx}. 판단\n{p}")
        body = "\n".join(lines)
    else:
        body = "\n".join(paragraphs)

    doc = ImportedDocument(
        id="judgment:prop0001",
        document_type=doc_type,
        title="대법원 2023다12345 판결",
        text=body,
        source=SourceRef(dataset="test", file="t.json", record_key="k1"),
    )
    opts = ChunkingOptions(target_chars=500, max_chars=800, merge_threshold=200, min_chars=200)
    chunks, _ = chunk_imported_document(doc, "test-v2", opts)
    assert chunks
    assert [c.order for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.text.strip()
        assert len(chunk.text) <= opts.max_chars


@settings(max_examples=100, deadline=None)
@given(
    list_specs=st.lists(
        st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=15),
                st.integers(min_value=0, max_value=3),
            ),
            max_size=8,
        ),
        max_size=5,
    ),
    k=st.integers(min_value=0, max_value=12),
    leg_floor=st.integers(min_value=0, max_value=4),
    rrf_k=st.integers(min_value=1, max_value=80),
)
def test_prop_rrf_fuser_ordering_uniqueness_and_floor_cap(
    list_specs: list[list[tuple[int, int]]], k: int, leg_floor: int, rrf_k: int
):
    """RRFFuser outputs <= k unique positive-score chunks sorted by (-score, id) and respects floor cap."""
    weights = {"w0": 0.0, "w1": 0.75, "w2": 1.0, "w3": 1.5}
    ranked_lists: list[list[ScoredChunk]] = []
    for li, specs in enumerate(list_specs):
        seen_in_list: set[str] = set()
        hits: list[ScoredChunk] = []
        for idx, w_idx in specs:
            cid = f"c{idx}"
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            hits.append(_make_chunk(cid, retriever=f"w{w_idx}", score=1.0))
        ranked_lists.append(hits)

    fused = RRFFuser(rrf_k=rrf_k, weights=weights, leg_floor=leg_floor).fuse(ranked_lists, k)
    assert len(fused) <= k
    ids = [h.chunk.id for h in fused]
    assert len(ids) == len(set(ids))
    assert all(h.score > 0 for h in fused)
    assert fused == sorted(fused, key=lambda h: (-h.score, h.chunk.id))

    if leg_floor > 0 and k >= 2 * len(ranked_lists) and all(
        ranked and weights.get(ranked[0].retriever, 1.0) > 0 for ranked in ranked_lists
    ):
        top1_ids = {ranked[0].chunk.id for ranked in ranked_lists}
        assert top1_ids <= set(ids)


@settings(max_examples=100, deadline=None)
@given(
    specs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=5),
            st.booleans(),
        ),
        max_size=20,
    ),
    k=st.integers(min_value=0, max_value=15),
    limit=st.integers(min_value=1, max_value=4),
)
def test_prop_dedup_per_doc_caps_only_non_statutes_and_preserves_order(
    specs: list[tuple[int, bool]], k: int, limit: int
):
    """Traces PR #38 & #42: non-statute hits are capped at `limit` per doc; statutes stay uncapped."""
    hits = [
        _make_chunk(
            f"hit-{idx}",
            doc_id=f"doc-{doc_num}",
            doc_type=DocumentType.statute if is_statute else DocumentType.judgment,
            score=100.0 - idx,
        )
        for idx, (doc_num, is_statute) in enumerate(specs)
    ]
    out = _dedup_per_doc(hits, k, limit=limit, exclude_types=frozenset({"statute"}))
    assert len(out) <= k
    indices = [int(h.chunk.id.split("-")[1]) for h in out]
    assert indices == sorted(indices)  # preserves input order
    per_doc: dict[str, int] = {}
    for h in out:
        if h.chunk.document_type != "statute":
            per_doc[h.chunk.document_id] = per_doc.get(h.chunk.document_id, 0) + 1
            assert per_doc[h.chunk.document_id] <= limit


@settings(max_examples=60, deadline=None)
@given(
    n_legs=st.integers(min_value=1, max_value=5),
    queries=st.lists(st.text(alphabet="가나다라 계약보증금판례 ", min_size=2, max_size=20), min_size=1, max_size=3),
    k=st.integers(min_value=1, max_value=6),
)
def test_prop_parallel_retriever_parity_with_sequential(n_legs: int, queries: list[str], k: int):
    """Traces PR #40: parallel leg collection matches sequential collection identically in hits, scores, and trace."""

    class FakeLeg:
        def __init__(self, name: str, idx: int) -> None:
            self.name = name
            self.idx = idx

        def retrieve(self, query: str, limit: int, filters: RetrievalFilters | None = None) -> list[ScoredChunk]:
            return [
                _make_chunk(f"{self.name}-c{i}", doc_id=f"d-{i}", score=1.0 / (i + 1 + self.idx), retriever=self.name)
                for i in range(min(limit, 4))
            ]

    legs = [FakeLeg(f"corp{i}:dense", i) for i in range(n_legs)]
    seq = HybridRetriever(list(legs), RRFFuser(leg_floor=1), NoopReranker(), k_leg=5, k_fused=10, parallel_legs=False)
    par = HybridRetriever(list(legs), RRFFuser(leg_floor=1), NoopReranker(), k_leg=5, k_fused=10, parallel_legs=True)

    r_seq = seq.retrieve_many(queries, k=k)
    r_par = par.retrieve_many(queries, k=k)
    assert [(h.chunk.id, h.score) for h in r_par] == [(h.chunk.id, h.score) for h in r_seq]
    assert par.last_trace == seq.last_trace
