"""Property-based tests for reference extraction, invented-fact guards, and QueryCondenser."""

from __future__ import annotations

from datetime import datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from legal_rag.llm import FakeChatModel
from legal_rag.rag.condenser import QueryCondenser, invented_facts
from legal_rag.schemas import StandaloneQuestion, Turn
from legal_rag.textutil.refs import extract_case_refs, extract_statute_refs

_LAWS = st.sampled_from(["민법", "형법", "주택임대차보호법", "근로기준법", "상법", "민사소송법"])
_CASE_TYPES = st.sampled_from(["다", "도", "두", "누", "가단", "가합", "헌마", "헌바"])
_HSPACE = st.sampled_from(["", " ", "\t", "\u00a0", "\u3000"])
_CASE_TUPLE = st.tuples(
    st.integers(min_value=1999, max_value=2025),
    _CASE_TYPES,
    st.integers(min_value=10, max_value=99999),
)


@settings(max_examples=100, deadline=None)
@given(
    cases=st.lists(_CASE_TUPLE, min_size=1, max_size=5),
    s1=st.lists(_HSPACE, min_size=5, max_size=5),
    s2=st.lists(_HSPACE, min_size=5, max_size=5),
)
def test_prop_extract_case_refs_dedup_order_and_space_invariant(
    cases: list[tuple[int, str, int]], s1: list[str], s2: list[str]
):
    """Traces test_case_spacing: horizontal spacing inside case numbers never alters extracted list."""
    compact_text = " ".join(f"{y}{t}{n}" for y, t, n in cases)
    spaced_text = " ".join(f"{y}{s1[i]}{t}{s2[i]}{n}" for i, (y, t, n) in enumerate(cases))
    expected_unique = list(dict.fromkeys(f"{y}{t}{n}" for y, t, n in cases))
    got_compact = extract_case_refs(compact_text)
    got_spaced = extract_case_refs(spaced_text)
    assert got_compact == got_spaced == expected_unique


@settings(max_examples=100, deadline=None)
@given(
    laws=st.lists(_LAWS, min_size=1, max_size=5),
    arts=st.lists(st.integers(min_value=1, max_value=999), min_size=5, max_size=5),
    spaces=st.lists(st.sampled_from(["", " ", "  "]), min_size=5, max_size=5),
)
def test_prop_extract_statute_refs_unique_and_ordered(laws: list[str], arts: list[int], spaces: list[str]):
    """Statute extraction returns deduplicated refs preserving first-occurrence order."""
    text = " ".join(f"{law}{spaces[i]}제{spaces[i]}{arts[i]}조" for i, law in enumerate(laws))
    refs = extract_statute_refs(text)
    keys = [(r.law_name, r.article, r.paragraph) for r in refs]
    assert len(keys) == len(set(keys))
    expected = list(dict.fromkeys((law, f"제{arts[i]}조", None) for i, law in enumerate(laws)))
    assert keys == expected


@settings(max_examples=100, deadline=None)
@given(
    prefix_digit=st.integers(min_value=1, max_value=9),
    base_years=st.integers(min_value=1, max_value=9),
    prefix_man=st.integers(min_value=1, max_value=9),
    base_man=st.integers(min_value=100, max_value=9000),
)
def test_prop_invented_facts_blocks_digit_substring_leaks(
    prefix_digit: int, base_years: int, prefix_man: int, base_man: int
):
    """Traces CE3 fix: shorter numerals inside longer user numerals never pass as grounded."""
    user_year = int(f"{prefix_digit}{base_years}")  # e.g. 25 vs 5 -> 5년 is substring of 25년
    user_msg = f"{user_year}년 10월 1일에 {prefix_man}{base_man}만원 계약했습니다."
    q_year = f"{base_years}년 동안 거주했는데 반환되나요?"
    assert invented_facts(q_year, users=[user_msg], window=[user_msg])
    q_amt = f"보증금 {base_man}만원을 돌려받나요?"
    assert invented_facts(q_amt, users=[user_msg], window=[user_msg])
    # Shortened month-day from user's YYYY년 MM월 DD일 date stays valid
    q_short_date = "10월 1일 계약 해지가 가능한가요?"
    assert invented_facts(q_short_date, users=[user_msg], window=[user_msg]) == []


@settings(max_examples=100, deadline=None)
@given(law1=_LAWS, law2=_LAWS, art=st.integers(min_value=1, max_value=999))
def test_prop_invented_facts_blocks_cross_law_statutes(law1: str, law2: str, art: int):
    """Traces CE3 fix: condenser inventing a different law for the same article number is caught."""
    turn_msg = f"{law1} 제{art}조가 궁금합니다."
    if law1 == law2:
        assert invented_facts(f"{law2} 제{art}조 적용 여부?", users=[turn_msg], window=[turn_msg]) == []
    else:
        assert invented_facts(f"{law2} 제{art}조 적용 여부?", users=[turn_msg], window=[turn_msg]) == [f"{law2} 제{art}조"]


@settings(max_examples=75, deadline=None)
@given(
    msg=st.text(min_size=1, max_size=60).filter(lambda s: s.strip() != ""),
    bad_amount=st.integers(min_value=100, max_value=999),
)
def test_prop_condenser_identity_and_invented_fallback(msg: str, bad_amount: int):
    """Traces 3ccb4a0 & 7f368fd: empty/zero history is untouched; invented rewrites fall back to user words."""
    empty_model = FakeChatModel({"StandaloneQuestion": [StandaloneQuestion(question="ignored")]})
    c_zero = QueryCondenser(empty_model, history_turns=0)
    history = [Turn(role="user", content="보증금 반환 질문입니다.", created_at=datetime(2026, 1, 1))]
    assert QueryCondenser(empty_model).condense(msg, []) == msg
    assert c_zero.condense(msg, history) == msg
    assert empty_model.calls == []

    bad_rewrite = f"보증금 {bad_amount}만원을 언제 돌려받나요?"
    bad_model = FakeChatModel({"StandaloneQuestion": [StandaloneQuestion(question=bad_rewrite)]})
    out = QueryCondenser(bad_model).condense(msg, history)
    if str(bad_amount) not in msg:
        assert out == f"보증금 반환 질문입니다. {msg.strip()}".strip()
