"""Deterministic grounding checks: every cited authority must exist in the evidence bundle."""

from __future__ import annotations

from typing import Iterable

from legal_rag.schemas import Evidence, EvidenceBundle, LegalAnswer, VerificationIssue, VerificationReport

from .citations import answer_text, extract_case_refs, extract_statute_refs


class Verifier:
    def verify(self, answer: LegalAnswer, bundle: EvidenceBundle, *, user_refs: Iterable[str] = (),
               own_clauses: Iterable[str] = (), prior_refs: Iterable[str] = ()) -> VerificationReport:
        """Check every authority the answer asserts against the evidence bundle.

        ``user_refs`` are statute or case references the user wrote in their own question.
        Repeating one of those (for example to say it could not be confirmed) is not
        fabrication, so they are exempt from the not-in-evidence checks. Citing one with a
        source id is still verified against that block.

        ``own_clauses`` are clause numbers of the user's own documents ("제5조" of a lease). They
        excuse an article the answer names without a law, and never one named with a law.

        ``prior_refs`` are what recent answers of this conversation cited: "근로기준법 제36조", a
        case number. The model reads those answers and repeats them when this turn's search does
        not return the statute again. Only the same law and article is excused; the article
        alone is excused when the answer names that law with an excused reference.
        """
        own_clauses, prior = set(own_clauses), set(prior_refs)
        prior.update(case for reference in list(prior) for case in extract_case_refs(reference))
        by_id = bundle.by_id()
        exempt_exact: set[str] = set()
        exempt_bare_articles: set[str] = set()
        for user_ref in user_refs:
            exempt_exact.add(user_ref)
            for ref in extract_statute_refs(user_ref):
                exempt_exact.add(ref.render())
                exempt_bare_articles.add(ref.article)
            exempt_exact.update(extract_case_refs(user_ref))
        evidence_statutes: set[str] = set()
        evidence_cases: set[str] = set()
        for item in bundle.items:
            law, article = item.header.get("Law"), item.header.get("Article")
            if article:
                evidence_statutes.add(article)
                if law:
                    evidence_statutes.add(f"{law} {article}")
            if case := item.header.get("Case number"):
                evidence_cases.add(case)
                evidence_cases.update(extract_case_refs(case))
            for ref in extract_statute_refs(item.text):
                evidence_statutes.update({ref.render(), ref.article})
            evidence_cases.update(extract_case_refs(item.text))

        issues: list[VerificationIssue] = []
        for citation in answer.citations:
            evidence = by_id.get(citation.source_id)
            if evidence is None:
                issues.append(VerificationIssue(kind="unknown_source_id", detail=f"{citation.source_id}: {citation.reference}"))
                continue
            if not self._block_supports(evidence, citation.reference):
                issues.append(VerificationIssue(kind="source_id_mismatch", detail=f"{citation.source_id}: {citation.reference}"))

        text = answer_text(answer)
        statute_refs = extract_statute_refs(text)
        repeated_laws = {ref.law_name for ref in statute_refs if ref.law_name and ref.render() in prior}
        for ref in statute_refs:
            if (
                ref.render() in exempt_exact
                or (ref.law_name is None and ref.article in exempt_bare_articles)
                or (ref.law_name is None and ref.article in own_clauses)
            ):
                continue
            if any(f"{law} {ref.article}" in prior for law in ([ref.law_name] if ref.law_name else repeated_laws)):
                continue
            if ref.render() not in evidence_statutes and ref.article not in evidence_statutes:
                issues.append(VerificationIssue(kind="statute_not_in_evidence", detail=ref.render()))
        case_refs = extract_case_refs(text)
        for case in case_refs:
            if case in exempt_exact or case in prior:
                continue
            if case not in evidence_cases:
                issues.append(VerificationIssue(kind="case_not_in_evidence", detail=case))

        return VerificationReport(
            ok=not issues,
            issues=issues,
            checked_statutes=[ref.render() for ref in statute_refs],
            checked_cases=case_refs,
        )

    @staticmethod
    def _block_supports(evidence: Evidence, reference: str) -> bool:
        haystack = " ".join([*evidence.header.values(), evidence.text])
        statute_refs = extract_statute_refs(reference)
        cases = extract_case_refs(reference)
        if not statute_refs and not cases:
            # A label naming no article or case number ("서울고등법원 판결") asserts no authority. The
            # model writes one when the block has no case number, and demanding the string in the
            # block stripped 22 of 80 Gemini answers (2026-10-05). The source id still has to exist,
            # and every article or case number in the answer text is checked separately.
            return True
        header_article = evidence.header.get("Article")
        header_law = evidence.header.get("Law")
        haystack_statutes = extract_statute_refs(haystack)
        for ref in statute_refs:
            in_header = header_article == ref.article and (ref.law_name is None or header_law == ref.law_name)
            in_text = any(
                found.article == ref.article and (ref.law_name is None or found.law_name in (None, ref.law_name))
                for found in haystack_statutes
            )
            if not (in_header or in_text):
                return False
        if cases:
            haystack_cases = set(extract_case_refs(haystack))
            header_case = evidence.header.get("Case number")
            for case in cases:
                if case not in haystack_cases and header_case != case:
                    return False
        return True
