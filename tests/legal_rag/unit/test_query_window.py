"""rag.evidence_window: a long chunk can show the part closest to the question instead of its head."""

import pytest

from legal_rag.config import Settings
from legal_rag.rag.context import ContextBuilder, query_window
from legal_rag.rag.orchestrator import _window_scorer
from legal_rag.reranking.cross_encoder import CrossEncoderReranker
from legal_rag.schemas import ScoredChunk
from tests.legal_rag.unit.test_schemas_misc import _chunk


def _keyword_scorer(word):
    calls = []

    def score(query, texts):
        calls.append((query, list(texts)))
        return [float(text.count(word)) for text in texts]
    return score, calls


def test_short_text_is_returned_whole_without_scoring():
    score, calls = _keyword_scorer("x")
    assert query_window("짧은 글", "q", score, 1500) == "짧은 글"
    assert calls == []


def test_window_is_centred_on_the_best_segment_and_marked_at_cut_ends():
    text = "가" * 3000 + "보증금반환" + "나" * 3000
    score, calls = _keyword_scorer("보증금반환")
    window = query_window(text, "보증금", score, 1500)
    assert "보증금반환" in window and window.startswith("…") and window.endswith("…")
    assert len(window) == 1500 + 2
    assert all(len(segment) == 500 for segment in calls[0][1]) and calls[0][0] == "보증금"


def test_window_clamps_to_the_start_and_end():
    head = query_window("핵심" + "가" * 4000, "q", _keyword_scorer("핵심")[0], 1500)
    assert head.startswith("핵심") and head.endswith("…") and not head.startswith("…")
    tail = query_window("가" * 4000 + "핵심", "q", _keyword_scorer("핵심")[0], 1500)
    assert tail.endswith("핵심") and tail.startswith("…")


def test_ties_keep_the_earliest_segment_so_no_signal_means_the_head():
    text = "가" * 5000
    assert query_window(text, "q", lambda q, texts: [0.0] * len(texts), 1500) == text[:1500] + "…"


def test_builder_uses_the_window_only_with_a_scorer_and_a_query():
    hits = [_bundle_hit("가" * 2000 + "핵심" + "나" * 2000)]
    score = _keyword_scorer("핵심")[0]
    assert "핵심" in ContextBuilder(1500, window_scorer=score).build(hits, query="q").items[0].text
    assert "핵심" not in ContextBuilder(1500, window_scorer=score).build(hits).items[0].text
    assert ContextBuilder(1500).build(hits, query="q").items[0].text == "가" * 1500 + "…"


def test_reranker_score_keeps_input_order():
    class Encoder:
        def predict(self, pairs, **kwargs):
            return [len(text) for _, text in pairs]
    reranker = CrossEncoderReranker("m", loader=lambda *a, **k: Encoder())
    assert reranker.score("q", ["abc", "a", "ab"]) == [3.0, 1.0, 2.0]
    assert reranker.score("q", []) == []


def test_scorer_is_off_by_default_and_refuses_a_noop_reranker():
    settings = Settings()
    assert settings.rag.evidence_window == "head" and _window_scorer(settings, object()) is None  # type: ignore[arg-type]
    on = Settings.model_validate({"rag": {"evidence_window": "query"}, "rerank": {"backend": "noop"}})
    with pytest.raises(ValueError, match="cross-encoder"):
        _window_scorer(on, object())  # type: ignore[arg-type]



def _bundle_hit(text):
    return ScoredChunk(chunk=_chunk().model_copy(update={"text": text}), score=1.0, retriever="t")
