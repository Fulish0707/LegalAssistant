"""Property-based tests for deterministic grounding verification, backfill, and stripping."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from legal_rag.schemas import Citation, CitationKind, Confidence, DocumentType, Evidence, EvidenceBundle, LegalAnswer, citation_kind
from legal_rag.verification import VerificationPolicy, Verifier, backfill_citations
from legal_rag.verification.policy import STRIP_NOTE

_LAW_NAMES = st.sampled_from(["민법", "형법", "주택임대차보호법", "근로기준법", "상법", "민사소송법"])
_ARTICLES = st.integers(min_value=1, max_value=999).flatmap(
    lambda n: st.one_of(
        st.just(f"제{n}조"),
        st.integers(min_value=2, max_value=9).map(lambda sub: f"제{n}조의{sub}"),
    )
)
_CASE_TYPES = st.sampled_from(["다", "도", "두", "누", "가단", "가합", "헌마"])
_CASE_NUMBERS = st.builds(
    lambda y, t, num: f"{y}{t}{num}",
    st.integers(min_value=2010, max_value=2025),
    _CASE_TYPES,
    st.integers(min_value=100, max_value=99999),
)
_DOC_TYPES = st.sampled_from(
    [
        DocumentType.statute,
        DocumentType.judgment,
        DocumentType.court_decision,
        DocumentType.patent_trial_decision,
        DocumentType.constitutional_decision,
        DocumentType.decision,
    ]
)


def _make_evidence(
    *,
    source_id: str = "S1",
    doc_type: DocumentType = DocumentType.statute,
    law: str | None = "주택임대차보호법",
    article: str | None = "제3조의3",
    case_no: str | None = None,
    text: str = "임대차 보증금 반환에 관한 근거 본문입니다.",
) -> Evidence:
    header: dict[str, str] = {"Type": "Statute" if doc_type is DocumentType.statute else "Case"}
    if law:
        header["Law"] = law
    if article:
        header["Article"] = article
    if case_no:
        header["Case number"] = case_no
    return Evidence(
        source_id=source_id,
        chunk_id=f"c-{source_id}",
        document_id=f"d-{source_id}",
        document_type=doc_type,
        header=header,
        text=text,
        score=0.9,
    )


def _answer(**kw) -> LegalAnswer:
    base = dict(
        summary="사실관계를 확인합니다.",
        legal_issues=["보증금 반환"],
        analysis="보증금 반환 여부를 검토합니다.",
        possible_actions=["내용증명 발송"],
        additional_information_needed=[],
        citations=[],
        uncertainty="",
        confidence=Confidence.high,
    )
    base.update(kw)
    return LegalAnswer(**base)


@settings(max_examples=100, deadline=None)
@given(law=_LAW_NAMES, article=_ARTICLES)
def test_prop_own_clauses_never_excuse_named_statute(law: str, article: str):
    """Traces 80833a7: contract clause numbers never vouch for any named statute."""
    bundle = EvidenceBundle(items=[_make_evidence(law="행정심판법", article="제99조", text="무관한 본문")])
    ans_named = _answer(analysis=f"{law} {article}에 따라 청구할 수 있습니다.")
    report = Verifier().verify(ans_named, bundle, own_clauses=[article])
    assert not report.ok
    assert any(i.kind == "statute_not_in_evidence" and i.detail == f"{law} {article}" for i in report.issues)

    ans_bare = _answer(analysis=f"{article}에 따라 청구할 수 있습니다.")
    assert Verifier().verify(ans_bare, bundle, own_clauses=[article]).ok


@settings(max_examples=100, deadline=None)
@given(law1=_LAW_NAMES, law2=_LAW_NAMES, article=_ARTICLES)
def test_prop_user_refs_cross_law_isolation(law1: str, law2: str, article: str):
    """Traces CE1 fix: user_refs for law1 excuses law1 and bare article, never law2 != law1."""
    bundle = EvidenceBundle(items=[_make_evidence(law="행정심판법", article="제99조", text="무관한 본문")])
    v = Verifier()
    assert v.verify(_answer(analysis=f"{law1} {article} 설명"), bundle, user_refs=[f"{law1} {article}"]).ok
    assert v.verify(_answer(analysis=f"{article} 설명"), bundle, user_refs=[f"{law1} {article}"]).ok
    if law1 != law2:
        rep = v.verify(_answer(analysis=f"{law2} {article} 설명"), bundle, user_refs=[f"{law1} {article}"])
        assert not rep.ok
        assert [i.detail for i in rep.issues] == [f"{law2} {article}"]


@settings(max_examples=100, deadline=None)
@given(law1=_LAW_NAMES, law2=_LAW_NAMES, art1=_ARTICLES, art2=_ARTICLES, case1=_CASE_NUMBERS, case2=_CASE_NUMBERS)
def test_prop_prior_refs_do_not_bleed_across_laws_or_articles(
    law1: str, law2: str, art1: str, art2: str, case1: str, case2: str
):
    """Traces 25af22c & a0259a0: prior_refs excuses repeated law+article/case only, never cross-law or other articles."""
    bundle = EvidenceBundle(items=[_make_evidence(law="행정심판법", article="제99조", text="무관한 본문")])
    v = Verifier()
    prior = [f"{law1} {art1}", case1]
    assert v.verify(_answer(analysis=f"{law1} {art1} 및 {case1} 판결"), bundle, prior_refs=prior).ok
    if law1 != law2:
        assert not v.verify(_answer(analysis=f"{law2} {art1} 설명"), bundle, prior_refs=prior).ok
    if art1 != art2 and not art1.startswith(art2):
        assert not v.verify(_answer(analysis=f"{law1} {art1} 및 {art2} 설명"), bundle, prior_refs=prior).ok
    if case1 != case2:
        assert not v.verify(_answer(analysis=f"{case2} 판결"), bundle, prior_refs=prior).ok


@settings(max_examples=100, deadline=None)
@given(law1=_LAW_NAMES, law2=_LAW_NAMES, art1=_ARTICLES, art2=_ARTICLES, case1=_CASE_NUMBERS, case2=_CASE_NUMBERS)
def test_prop_block_supports_requires_all_refs_in_label(
    law1: str, law2: str, art1: str, art2: str, case1: str, case2: str
):
    """Traces CE2 fix: a citation label naming two refs succeeds iff the cited block supports both."""
    ev = _make_evidence(doc_type=DocumentType.judgment, law=law1, article=art1, case_no=case1, text=f"{law1} {art1} {case1}")
    v = Verifier()
    assert v._block_supports(ev, f"{law1} {art1}")
    if (law1, art1) != (law2, art2) and (law1 != law2 or not art1.startswith(art2)):
        assert not v._block_supports(ev, f"{law1} {art1}, {law2} {art2}")
    if case1 != case2:
        assert not v._block_supports(ev, f"{case1}, {case2}")


@settings(max_examples=100, deadline=None)
@given(doc_type=_DOC_TYPES, law=_LAW_NAMES, article=_ARTICLES, case_no=_CASE_NUMBERS)
def test_prop_backfill_idempotent_and_self_verifying(doc_type: DocumentType, law: str, article: str, case_no: str):
    """Traces 2f7c373: backfill adds grounded block citations idempotently with matching CitationKind."""
    is_statute = doc_type is DocumentType.statute
    ev = _make_evidence(
        source_id="S1",
        doc_type=doc_type,
        law=law if is_statute else None,
        article=article if is_statute else None,
        case_no=None if is_statute else case_no,
        text=f"{law} {article}" if is_statute else f"{case_no} 판결에서 {law} {article}가 적용됩니다.",
    )
    bundle = EvidenceBundle(items=[ev])
    ans = _answer(analysis=f"{law} {article}" if is_statute else f"{case_no} 판결과 {law} {article}")
    once = backfill_citations(ans, bundle)
    twice = backfill_citations(once, bundle)
    assert once == twice
    assert once.citations
    expected_kind: CitationKind = citation_kind(doc_type)
    assert all(c.source_id == "S1" and c.kind is expected_kind for c in once.citations)
    assert Verifier().verify(once, bundle).ok


@settings(max_examples=75, deadline=None)
@given(
    kept_case=_CASE_NUMBERS,
    extra_digit=st.integers(min_value=10, max_value=99),
    art_base=st.integers(min_value=1, max_value=200),
)
def test_prop_strip_cleans_ungrounded_and_preserves_superstrings(kept_case: str, extra_digit: int, art_base: int):
    """Traces 0e20975 & CE5: strip clears ungrounded sentences across all fields while keeping superstrings."""
    long_case = f"{kept_case}{extra_digit}"
    short_art = f"제{art_base}조"
    branch_art = f"제{art_base}조의3"
    bundle = EvidenceBundle(
        items=[
            _make_evidence(
                source_id="S1",
                doc_type=DocumentType.judgment,
                law="주택임대차보호법",
                article=branch_art,
                case_no=long_case,
                text=f"주택임대차보호법 {branch_art} 및 {long_case} 판결",
            )
        ]
    )
    bad_case = f"{kept_case[:-1]}" if kept_case[:-1].endswith(tuple("0123456789")) and len(kept_case) > 7 else "2099다123"
    ans = _answer(
        summary=f"{long_case} 판결은 인정됩니다. {bad_case} 판결은 근거가 없습니다.",
        legal_issues=[f"{branch_art} 적용", f"헌법 {short_art} 쟁점"],
        analysis=f"주택임대차보호법 {branch_art}가 적용됩니다. {bad_case} 판결 참조.",
        possible_actions=[f"{long_case} 판례 검토", f"헌법 {short_art} 청구"],
        additional_information_needed=[f"헌법 {short_art} 확인", "계약일 확인"],
        uncertainty=f"헌법 {short_art} 여부는 불확실합니다. 계약 만료일이 중요합니다.",
        citations=[Citation(source_id="S9", kind=CitationKind.statute, reference=f"헌법 {short_art}")],
    )
    v = Verifier()
    report = v.verify(ans, bundle)
    assert not report.ok
    stripped = VerificationPolicy().strip(ans, report)
    assert stripped.confidence is Confidence.low
    assert stripped.citations == []
    assert long_case in stripped.summary
    assert branch_art in stripped.analysis
    assert stripped.legal_issues == [f"{branch_art} 적용"]
    assert stripped.possible_actions == [f"{long_case} 판례 검토"]
    assert stripped.additional_information_needed == ["계약일 확인"]
    model_unc, _, note = stripped.uncertainty.partition(STRIP_NOTE)
    assert "계약 만료일이 중요합니다." in model_unc
    assert note
    # Strip the diagnostic STRIP_NOTE suffix (as answer_replay does) and confirm zero ungrounded refs remain.
    cleaned = stripped.model_copy(update={"uncertainty": model_unc.strip()})
    assert v.verify(cleaned, bundle).ok
