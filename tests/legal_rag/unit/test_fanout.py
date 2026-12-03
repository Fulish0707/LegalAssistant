import json

import pytest

from legal_rag.config import load_settings
from legal_rag.factory import build_corpus_legs
from legal_rag.ingestion import import_processed as importer
from legal_rag.retrieval.index_builder import build_index


def settings(tmp_path, version="a", **retrieval):
    overrides = {"paths": {"root": str(tmp_path)}, "corpus": {"version": version},
                 "embedding": {"backend": "fake"}}
    if retrieval:
        overrides["retrieval"] = retrieval
    return load_settings(profile="default", overrides=overrides)


def make_corpus(tmp_path, version, terms):
    """Index one tiny corpus whose vocabulary is `terms`, so BM25 df differs per corpus."""
    source = tmp_path / f"src-{version}"
    source.mkdir()
    docs = [dict(document_id=f"{version}-doc{i}", document_type="statute",
                 legal_domain=version, title=f"{version} 법", text=f"{term} 조문 내용",
                 metadata={}) for i, term in enumerate(terms)]
    chunks = [dict(d, chunk_id=f"{version}-chunk{i}", chunk_index=0, total_chunks=1)
              for i, d in enumerate(docs)]
    for name, rows in (("documents.jsonl", docs), ("chunks.jsonl", chunks)):
        (source / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    cfg = settings(tmp_path, version)
    importer.import_processed(source, cfg)
    build_index(cfg)
    return cfg


def test_legs_are_named_after_their_corpus(tmp_path):
    make_corpus(tmp_path, "alpha", ["특허", "상표"])
    make_corpus(tmp_path, "beta", ["절도", "사기"])
    cfg = settings(tmp_path, "alpha", corpora=["alpha", "beta"])
    legs = build_corpus_legs(cfg)
    assert [leg.name for leg in legs] == [
        "alpha:dense", "alpha:sparse", "beta:dense", "beta:sparse"]


def test_each_corpus_sparse_leg_uses_its_own_statistics(tmp_path):
    # The point of per-corpus BM25: a term only beta knows must still retrieve beta hits,
    # and must not be silently dropped because alpha's df lacks it.
    make_corpus(tmp_path, "alpha", ["특허", "상표"])
    make_corpus(tmp_path, "beta", ["절도", "사기"])
    cfg = settings(tmp_path, "alpha", corpora=["alpha", "beta"])
    legs = {leg.name: leg for leg in build_corpus_legs(cfg)}
    assert legs["beta:sparse"].retrieve("절도", 5)
    assert not legs["alpha:sparse"].retrieve("절도", 5)


def test_hits_carry_the_corpus_qualified_retriever_name(tmp_path):
    make_corpus(tmp_path, "alpha", ["특허", "상표"])
    cfg = settings(tmp_path, "alpha", corpora=["alpha"])
    legs = {leg.name: leg for leg in build_corpus_legs(cfg)}
    hits = legs["alpha:sparse"].retrieve("특허", 5)
    assert hits and all(hit.retriever == "alpha:sparse" for hit in hits)


def test_a_corpus_indexed_with_another_embedder_is_named_in_the_error(tmp_path):
    from legal_rag.factory import IndexCompatibilityError
    make_corpus(tmp_path, "alpha", ["특허"])
    make_corpus(tmp_path, "beta", ["절도"])
    index = settings(tmp_path, "beta").index_corpus_dir() / "index.json"
    metadata = json.loads(index.read_text())
    metadata["embedder"] = "bge-m3:1024"
    index.write_text(json.dumps(metadata), encoding="utf-8")
    cfg = settings(tmp_path, "alpha", corpora=["alpha", "beta"])
    with pytest.raises(IndexCompatibilityError) as excinfo:
        build_corpus_legs(cfg)
    assert "beta" in str(excinfo.value) and "embedder" in str(excinfo.value)


def test_leg_weights_multiply_corpus_and_retriever_weights(tmp_path):
    from legal_rag.factory import fusion_weights
    cfg = settings(tmp_path, "alpha", corpora=["alpha", "beta"],
                   corpus_weights={"beta": 0.5}, dense_weight=1.0, sparse_weight=2.0)
    weights = fusion_weights(cfg)
    assert weights == {"alpha:dense": 1.0, "alpha:sparse": 2.0,
                       "beta:dense": 0.5, "beta:sparse": 1.0}


def test_a_down_weighted_corpus_ranks_below_a_full_weight_one(tmp_path):
    from legal_rag.retrieval.fusion import RRFFuser
    from legal_rag.schemas import Chunk, ChunkMetadata, DocumentType, ScoredChunk

    def hit(chunk_id, retriever):
        chunk = Chunk(id=chunk_id, document_id=chunk_id, document_type=DocumentType.statute,
                      path="p", order=0, text="t", title="t",
                      metadata=ChunkMetadata(dataset="d", corpus_version="v"))
        return ScoredChunk(chunk=chunk, score=1.0, retriever=retriever)

    fuser = RRFFuser(rrf_k=60, weights={"alpha:dense": 1.0, "beta:dense": 0.2})
    fused = fuser.fuse([[hit("beta-top", "beta:dense")],
                        [hit("alpha-1", "alpha:dense"), hit("alpha-2", "alpha:dense")]], k=3)
    assert [h.chunk.id for h in fused] == ["alpha-1", "alpha-2", "beta-top"]


def test_configured_corpora_produce_a_retriever_spanning_both(tmp_path):
    from legal_rag.factory import build_hybrid_retriever
    make_corpus(tmp_path, "alpha", ["특허", "상표"])
    make_corpus(tmp_path, "beta", ["절도", "사기"])
    cfg = settings(tmp_path, "alpha", corpora=["alpha", "beta"])
    retriever = build_hybrid_retriever(cfg)
    assert [leg.name for leg in retriever.legs] == [
        "alpha:dense", "alpha:sparse", "beta:dense", "beta:sparse"]
    hits = retriever.retrieve("절도", k=5)
    assert any(hit.chunk.id.startswith("beta") for hit in hits)


def test_no_configured_corpora_keeps_single_corpus_behaviour(tmp_path):
    from legal_rag.factory import build_hybrid_retriever
    make_corpus(tmp_path, "alpha", ["특허"])
    retriever = build_hybrid_retriever(settings(tmp_path, "alpha"))
    assert [leg.name for leg in retriever.legs] == ["alpha:dense", "alpha:sparse"]


def test_selecting_a_leg_kind_spans_every_corpus(tmp_path):
    from legal_rag.factory import build_hybrid_retriever, select_legs
    make_corpus(tmp_path, "alpha", ["특허"])
    make_corpus(tmp_path, "beta", ["절도"])
    cfg = settings(tmp_path, "alpha", corpora=["alpha", "beta"])
    retriever = build_hybrid_retriever(cfg)
    sparse = select_legs(retriever, "sparse")
    assert [leg.name for leg in sparse.legs] == ["alpha:sparse", "beta:sparse"]
    assert [leg.name for leg in select_legs(retriever, "hybrid").legs] == [
        leg.name for leg in retriever.legs]


def test_selecting_an_unknown_leg_kind_lists_what_exists(tmp_path):
    from legal_rag.factory import build_hybrid_retriever, select_legs
    make_corpus(tmp_path, "alpha", ["특허"])
    retriever = build_hybrid_retriever(settings(tmp_path, "alpha"))
    with pytest.raises(ValueError, match="alpha:dense"):
        select_legs(retriever, "nonsense")


def test_distinct_stores_are_closed_once_each(tmp_path):
    from legal_rag.factory import build_hybrid_retriever, close_legs
    make_corpus(tmp_path, "alpha", ["특허"])
    make_corpus(tmp_path, "beta", ["절도"])
    retriever = build_hybrid_retriever(settings(tmp_path, "alpha", corpora=["alpha", "beta"]))
    closed = []
    for leg in retriever.legs:
        leg.store.close = lambda store=leg.store: closed.append(store)
    close_legs(retriever)
    # Four legs, but only two stores: each corpus's dense and sparse legs share one, and
    # in embedded mode a store left open keeps an exclusive lock on its index directory.
    assert len(closed) == 2
    assert len({id(store) for store in closed}) == 2


def test_a_narrowed_retriever_reports_which_leg_it_is(tmp_path):
    from legal_rag.factory import build_hybrid_retriever, select_legs
    make_corpus(tmp_path, "alpha", ["특허"])
    retriever = build_hybrid_retriever(settings(tmp_path, "alpha"))
    assert select_legs(retriever, "sparse").name == "sparse"
    assert select_legs(retriever, "hybrid").name == "hybrid"


def test_a_supplied_reranker_and_embedder_are_shared_rather_than_rebuilt(tmp_path):
    # One reranker per corpus would put several copies of a cross-encoder on the same GPU.
    from legal_rag.factory import build_embedder, build_hybrid_retriever, close_legs
    from legal_rag.reranking import NoopReranker
    make_corpus(tmp_path, "alpha", ["특허"])
    make_corpus(tmp_path, "beta", ["절도"])
    cfg = settings(tmp_path, "alpha")
    shared, embedder = NoopReranker(), build_embedder(cfg)
    first = build_hybrid_retriever(cfg, embedder=embedder, reranker=shared)
    second = build_hybrid_retriever(settings(tmp_path, "beta"), embedder=embedder, reranker=shared)
    assert first.reranker is shared and second.reranker is shared
    # Closing one retriever's stores leaves the shared reranker usable by the other.
    close_legs(first)
    assert second.reranker is shared
    close_legs(second)
    unshared = build_hybrid_retriever(cfg)
    assert unshared.reranker is not shared
    close_legs(unshared)


def test_leg_floor_setting_reaches_the_fuser(tmp_path):
    from legal_rag.factory import build_hybrid_retriever
    make_corpus(tmp_path, "alpha", ["특허"])
    assert build_hybrid_retriever(settings(tmp_path, "alpha")).fuser.leg_floor == 0
    assert build_hybrid_retriever(settings(tmp_path, "alpha", leg_floor=3)).fuser.leg_floor == 3


def test_can_parallelize_legs_respects_embedded_stores():
    from types import SimpleNamespace
    from legal_rag.retrieval.hybrid import _can_parallelize_legs

    server_legs = [SimpleNamespace(store=SimpleNamespace(_server=True)), SimpleNamespace(store=SimpleNamespace(_server=True))]
    embedded_legs = [SimpleNamespace(store=SimpleNamespace(_server=True)), SimpleNamespace(store=SimpleNamespace(_server=False))]
    assert _can_parallelize_legs(server_legs) is True
    assert _can_parallelize_legs(embedded_legs) is False
    assert _can_parallelize_legs(server_legs[:1]) is False


def test_parallel_legs_overlap_and_match_sequential_parity():
    import time
    from types import SimpleNamespace
    from legal_rag.reranking import NoopReranker
    from legal_rag.retrieval.dense import DenseRetriever
    from legal_rag.retrieval.fusion import RRFFuser
    from legal_rag.retrieval.hybrid import HybridRetriever
    from legal_rag.schemas import Chunk, ChunkMetadata, DocumentType, ScoredChunk

    def _chunk(cid: str, score: float, retriever: str) -> ScoredChunk:
        c = Chunk(id=cid, document_id=cid, document_type=DocumentType.statute, path="p", order=0, text="내용", title="제목",
                  metadata=ChunkMetadata(dataset="d", corpus_version="v"))
        return ScoredChunk(chunk=c, score=score, retriever=retriever)

    class _SlowEmbedder:
        def embed_query(self, query: str) -> list[float]:
            time.sleep(0.05)
            return [1.0, 0.0]

    class _ServerDenseStore:
        _server = True

        def __init__(self, cid: str, score: float) -> None:
            self.cid, self.score = cid, score

        def search_dense(self, vector, k, filters=None):
            time.sleep(0.05)
            return [(_chunk(self.cid, self.score, "dense").chunk, self.score)]

    class _SlowSparseLeg:
        store = SimpleNamespace(_server=True)

        def __init__(self, name: str, cid: str, score: float) -> None:
            self.name, self.cid, self.score = name, cid, score

        def retrieve(self, query: str, k: int, filters=None) -> list[ScoredChunk]:
            time.sleep(0.05)
            return [_chunk(self.cid, self.score, self.name)]

    embedder = _SlowEmbedder()
    d1 = DenseRetriever(_ServerDenseStore("c1", 0.9), embedder)
    d1.name = "a:dense"
    d2 = DenseRetriever(_ServerDenseStore("c2", 0.8), embedder)
    d2.name = "b:dense"
    s1 = _SlowSparseLeg("a:sparse", "c3", 0.7)
    s2 = _SlowSparseLeg("b:sparse", "c2", 0.6)
    legs = [d1, s1, d2, s2]

    fuser = RRFFuser(rrf_k=60)
    seq = HybridRetriever(legs, fuser, NoopReranker(), k_leg=5, k_fused=10, parallel_legs=False)
    par = HybridRetriever(legs, fuser, NoopReranker(), k_leg=5, k_fused=10, parallel_legs=True)

    t0 = time.perf_counter()
    seq_hits = seq.retrieve_many(["질의"], k=4)
    t_seq = time.perf_counter() - t0

    t0 = time.perf_counter()
    par_hits = par.retrieve_many(["질의"], k=4)
    t_par = time.perf_counter() - t0

    assert [h.chunk.id for h in par_hits] == [h.chunk.id for h in seq_hits]
    assert [h.score for h in par_hits] == [h.score for h in seq_hits]
    assert list(par.last_trace.keys()) == list(seq.last_trace.keys())
    assert par.last_trace == seq.last_trace
    assert t_par < t_seq * 0.75
