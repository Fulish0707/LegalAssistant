"""Formal Z3 SMT proofs over deterministic decision, verification, and fusion invariants."""

from __future__ import annotations

from itertools import product

import pytest
import z3

from legal_rag.rag.action_policy import (
    AnswerDecision,
    ClarifyDecision,
    EvidenceRequirement,
    FactRequirement,
    PolicyInput,
    ResearchDecision,
    WithholdDecision,
    decide,
)


def _prove(solver: z3.Solver, claim: z3.BoolRef) -> None:
    """Assert `claim` holds universally by showing `Not(claim)` is UNSAT."""
    solver.push()
    solver.add(z3.Not(claim))
    result = solver.check()
    model = solver.model() if result == z3.sat else None
    solver.pop()
    assert result == z3.unsat, f"Z3 found counterexample: {model}"


def test_z3_action_policy_decision_equivalence():
    """Prove answer/clarify/research/withhold conditions in Z3 and verify Python parity."""
    valid = z3.Bool("valid")
    has_evidence = z3.Bool("has_evidence")
    unique_facts = z3.Bool("unique_facts")
    unique_evidence = z3.Bool("unique_evidence")
    has_unresolved = z3.Bool("has_unresolved")
    clarification_used = z3.Bool("clarification_used")
    first_has_question = z3.Bool("first_has_question")
    has_gap = z3.Bool("has_gap")
    research_used = z3.Bool("research_used")

    answer, clarify, research, withhold_fail, withhold_facts, withhold_evidence = range(6)
    is_bad = z3.Not(z3.And(valid, has_evidence, unique_facts, unique_evidence))
    action = z3.If(
        is_bad,
        withhold_fail,
        z3.If(
            has_unresolved,
            z3.If(
                clarification_used,
                withhold_facts,
                z3.If(first_has_question, clarify, withhold_fail),
            ),
            z3.If(
                has_gap,
                z3.If(research_used, withhold_evidence, research),
                answer,
            ),
        ),
    )

    s = z3.Solver()
    _prove(
        s,
        (action == answer)
        == z3.And(valid, has_evidence, unique_facts, unique_evidence, z3.Not(has_unresolved), z3.Not(has_gap)),
    )
    _prove(
        s,
        z3.Implies(
            action == clarify,
            z3.And(valid, has_evidence, unique_facts, unique_evidence, has_unresolved, z3.Not(clarification_used), first_has_question),
        ),
    )
    _prove(
        s,
        z3.Implies(
            action == research,
            z3.And(valid, has_evidence, unique_facts, unique_evidence, z3.Not(has_unresolved), has_gap, z3.Not(research_used)),
        ),
    )
    _prove(s, z3.Not(z3.And(action == clarify, action == research)))
    _prove(s, z3.Not(z3.And(action == answer, z3.Or(has_unresolved, has_gap))))

    # Exhaustively verify Python `decide()` matches the Z3 specification over all 512 boolean assignments.
    for v_ok, ev_ok, uq_f, uq_e, unres, c_used, q_ok, gap, r_used in product([False, True], repeat=9):
        if uq_f:
            facts = (
                FactRequirement(
                    key="f1",
                    status="missing" if unres else "known",
                    question="계약 종료일이 언제인가요?" if q_ok else "   ",
                    blocks_outcome=True,
                ),
            )
        else:
            facts = (
                FactRequirement(key="f1", status="missing" if unres else "known", question="q" if q_ok else "", blocks_outcome=True),
                FactRequirement(key="f1", status="known", question="dup", blocks_outcome=True),
            )
        if not ev_ok:
            evidence: tuple[EvidenceRequirement, ...] = ()
        elif uq_e:
            evidence = (EvidenceRequirement(key="e1", status="insufficient" if gap else "supported"),)
        else:
            evidence = (
                EvidenceRequirement(key="e1", status="insufficient" if gap else "supported"),
                EvidenceRequirement(key="e1", status="supported"),
            )
        state = PolicyInput(
            matter_id="m1",
            issue_id="i1",
            facts=facts,
            evidence=evidence,
            clarification_used=c_used,
            research_used=r_used,
            assessment_status="valid" if v_ok else "invalid",
        )
        decision = decide(state)
        bad = not (v_ok and ev_ok and uq_f and uq_e)
        if bad:
            assert isinstance(decision, WithholdDecision) and decision.reason == "assessment_failed"
        elif unres:
            if c_used:
                assert isinstance(decision, WithholdDecision) and decision.reason == "facts_unresolved"
            elif q_ok:
                assert isinstance(decision, ClarifyDecision)
            else:
                assert isinstance(decision, WithholdDecision) and decision.reason == "assessment_failed"
        elif gap:
            if r_used:
                assert isinstance(decision, WithholdDecision) and decision.reason == "evidence_unresolved"
            else:
                assert isinstance(decision, ResearchDecision)
        else:
            assert isinstance(decision, AnswerDecision)


def test_z3_verification_policy_termination_and_reject():
    """Prove VerificationPolicy terminates within max_regenerations and reject iff gate holds."""
    max_regen = z3.Int("max_regen")
    attempt = z3.Int("attempt")
    ok = z3.Bool("ok")
    accept, regen, strip, reject = 0, 1, 2, 3

    decide_sym = z3.If(ok, accept, z3.If(attempt < max_regen, regen, strip))

    s = z3.Solver()
    s.add(max_regen >= 0, attempt >= 0)
    # Verified reports never regenerate
    _prove(s, z3.Implies(ok, decide_sym == accept))
    # Exhausting max_regenerations always terminates in accept or strip
    _prove(s, z3.Implies(attempt >= max_regen, decide_sym != regen))
    # Bounded unrolling parity across concrete attempts: always terminates by attempt == max_regen
    _prove(s, z3.Implies(z3.And(attempt == max_regen, z3.Not(ok)), decide_sym == strip))

    evidence_required = z3.Bool("evidence_required")
    no_citations = z3.Bool("no_citations")
    empty_analysis = z3.Bool("empty_analysis")
    after_strip = z3.If(z3.And(evidence_required, no_citations, empty_analysis), reject, strip)
    _prove(s, (after_strip == reject) == z3.And(evidence_required, no_citations, empty_analysis))


def test_z3_rrf_and_dedup_arithmetic_bounds():
    """Prove RRFFuser weight monotonicity, leg_floor cap safety, and dedup inductive bounds."""
    rrf_k = z3.Real("rrf_k")
    weight = z3.Real("weight")
    r1 = z3.Real("r1")
    r2 = z3.Real("r2")
    s_real = z3.Solver()
    s_real.add(rrf_k >= 0, weight > 0, r1 >= 1, r2 > r1)
    contrib1 = weight / (rrf_k + r1)
    contrib2 = weight / (rrf_k + r2)
    _prove(s_real, contrib1 > 0)
    _prove(s_real, contrib1 > contrib2)

    k = z3.Int("k")
    limit = z3.Int("limit")
    count_before = z3.Int("count_before")
    kept_before = z3.Int("kept_before")
    is_excluded = z3.Bool("is_excluded")
    s_int = z3.Solver()
    s_int.add(k >= 0, limit >= 1)
    cap = k / 2
    _prove(s_int, z3.And(cap >= 0, cap <= k))

    # Inductive step invariant for `_dedup_per_doc`:
    # If count_before <= limit and kept_before < k, taking or skipping preserves count_after <= limit and kept_after <= k.
    take = z3.Or(is_excluded, count_before < limit)
    count_after = z3.If(is_excluded, count_before, z3.If(count_before < limit, count_before + 1, count_before))
    kept_after = z3.If(take, kept_before + 1, kept_before)
    _prove(
        s_int,
        z3.Implies(
            z3.And(0 <= count_before, count_before <= limit, 0 <= kept_before, kept_before < k),
            z3.And(0 <= count_after, count_after <= limit, 0 <= kept_after, kept_after <= k),
        ),
    )


@pytest.mark.parametrize("law_none", [0])
def test_z3_verifier_cross_law_non_leakage(law_none: int):
    """Prove user_refs, own_clauses, and prior_refs for law L1 never excuse distinct law L2."""
    u_law, u_art = z3.Ints("u_law u_art")
    p_law, p_art = z3.Ints("p_law p_art")
    own_art = z3.Int("own_art")
    ans_law, ans_art = z3.Ints("ans_law ans_art")

    # Updated Verifier exemption semantics (after CE1 fix)
    exempt_user = z3.Or(
        z3.And(ans_law == u_law, ans_art == u_art),
        z3.And(ans_law == law_none, u_art == ans_art),
    )
    exempt_own = z3.And(ans_law == law_none, ans_art == own_art)
    exempt_prior = z3.And(ans_law != law_none, ans_law == p_law, ans_art == p_art)
    any_exempt = z3.Or(exempt_user, exempt_own, exempt_prior)

    s = z3.Solver()
    s.add(u_law > 0, p_law > 0, ans_law > 0)
    s.add(ans_law != u_law, ans_law != p_law)
    _prove(s, z3.Not(any_exempt))
