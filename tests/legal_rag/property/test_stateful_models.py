"""Stateful Hypothesis models for PolicyStateStore parity, webapp workspace isolation, and citation_guard."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, invariant, rule

from legal_rag.rag.policy_state import (
    InMemoryPolicyStateStore,
    PolicyRequestError,
    SQLitePolicyStateStore,
)

_ROOT = Path(__file__).resolve().parents[3]


def _load_webapp_module(name: str):
    path = _ROOT / "webapp" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_webapp_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chat_store = _load_webapp_module("chat_store")
citation_guard = _load_webapp_module("citation_guard")


class PolicyStateEquivalenceMachine(RuleBasedStateMachine):
    """Verify InMemoryPolicyStateStore and SQLitePolicyStateStore match identically on all sequences."""

    conversations = st.sampled_from(["c1", "c2"])
    request_ids = st.sampled_from(["r1", "r2", "r3"])
    fingerprints = st.sampled_from(["fpA", "fpB"])
    matters = st.sampled_from(["m1", "m2"])
    issues = st.sampled_from(["i1", "i2"])
    payloads = st.sampled_from(['{"ok":true}', '{"action":"clarify"}'])

    @initialize()
    def setup_stores(self):
        self.tmpdir = tempfile.mkdtemp(prefix="hyp_policy_")
        self.mem = InMemoryPolicyStateStore()
        self.sql = SQLitePolicyStateStore(Path(self.tmpdir) / "policy.sqlite")
        self.clarified: set[tuple[str, str, str]] = set()
        self.researched: set[tuple[str, str]] = set()

    def teardown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    @staticmethod
    def _call_both(fn_mem, fn_sql):
        try:
            res_mem = fn_mem()
            err_mem = None
        except PolicyRequestError as exc:
            res_mem = None
            err_mem = type(exc)
        try:
            res_sql = fn_sql()
            err_sql = None
        except PolicyRequestError as exc:
            res_sql = None
            err_sql = type(exc)
        assert err_mem is err_sql, f"error mismatch: mem={err_mem} sql={err_sql}"
        assert res_mem == res_sql, f"result mismatch: mem={res_mem!r} sql={res_sql!r}"
        return err_mem is None, res_mem

    @rule(conv=conversations, req=request_ids, fp=fingerprints)
    def claim(self, conv: str, req: str, fp: str):
        self._call_both(
            lambda: self.mem.claim_request(conv, req, fp),
            lambda: self.sql.claim_request(conv, req, fp),
        )

    @rule(conv=conversations, matter=matters, issue=issues)
    def reserve_clarification(self, conv: str, matter: str, issue: str):
        ok, _ = self._call_both(
            lambda: self.mem.reserve_clarification(conv, matter, issue),
            lambda: self.sql.reserve_clarification(conv, matter, issue),
        )
        if ok:
            self.clarified.add((conv, matter, issue))

    @rule(conv=conversations, req=request_ids)
    def reserve_research(self, conv: str, req: str):
        ok, _ = self._call_both(
            lambda: self.mem.reserve_research(conv, req),
            lambda: self.sql.reserve_research(conv, req),
        )
        if ok:
            self.researched.add((conv, req))

    @rule(conv=conversations, req=request_ids, payload=payloads)
    def complete(self, conv: str, req: str, payload: str):
        self._call_both(
            lambda: self.mem.complete_request(conv, req, payload),
            lambda: self.sql.complete_request(conv, req, payload),
        )

    @rule(conv=conversations, req=request_ids)
    def fail(self, conv: str, req: str):
        self._call_both(
            lambda: self.mem.fail_request(conv, req),
            lambda: self.sql.fail_request(conv, req),
        )

    @invariant()
    def budgets_are_monotone_and_equal(self):
        for conv in ("c1", "c2"):
            for matter in ("m1", "m2"):
                for issue in ("i1", "i2"):
                    m_val = self.mem.clarification_used(conv, matter, issue)
                    s_val = self.sql.clarification_used(conv, matter, issue)
                    assert m_val == s_val
                    if (conv, matter, issue) in self.clarified:
                        assert m_val is True
            for req in ("r1", "r2", "r3"):
                m_val = self.mem.research_used(conv, req)
                s_val = self.sql.research_used(conv, req)
                assert m_val == s_val
                if (conv, req) in self.researched:
                    assert m_val is True


TestPolicyStateEquivalence = PolicyStateEquivalenceMachine.TestCase
TestPolicyStateEquivalence.settings = settings(max_examples=40, stateful_step_count=25, deadline=None)


class ChatStoreIsolationMachine(RuleBasedStateMachine):
    """Traces 6e95786 & f73086a: verify multi-user isolation and at-most-once request claims."""

    users = st.sampled_from(["alice", "bob"])
    convs = st.integers(min_value=0, max_value=4)
    roles = st.sampled_from(["user", "assistant"])
    contents = st.sampled_from(["전세 보증금 문의", "임차권등기명령 안내", "계약서 제5조"])
    req_ids = st.sampled_from(["req-1", "req-2", "req-3"])

    claimed_reqs = Bundle("claimed")

    @initialize()
    def setup_db(self):
        self.tmpdir = tempfile.mkdtemp(prefix="hyp_chat_")
        self.conn = chat_store.open_connection(str(Path(self.tmpdir) / "chat.sqlite"))
        chat_store.ensure_database_schema(self.conn)
        # Model: {(user, conv): [(role, content), ...]}, claimed: set[(user, req)]
        self.model_msgs: dict[tuple[str, int], list[tuple[str, str]]] = {}
        self.model_claimed: set[tuple[str, str]] = set()

    def teardown(self):
        self.conn.close()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    @rule(user=users, conv=convs, role=roles, content=contents)
    def add_msg(self, user: str, conv: int, role: str, content: str):
        sources = [{"source_id": "S1"}] if role == "assistant" else None
        chat_store.add_chat_message(self.conn, user, role, content, conversation=conv, sources=sources)
        self.model_msgs.setdefault((user, conv), []).append((role, content))

    @rule(user=users, conv=convs)
    def delete_conv(self, user: str, conv: int):
        chat_store.delete_conversation_rows(self.conn, user, conv)
        self.model_msgs.pop((user, conv), None)

    @rule(user=users)
    def clear_user(self, user: str):
        chat_store.clear_user_history(self.conn, user)
        for key in [k for k in self.model_msgs if k[0] == user]:
            self.model_msgs.pop(key, None)
        self.model_claimed = {k for k in self.model_claimed if k[0] != user}

    @rule(user=users, req=req_ids)
    def claim_request(self, user: str, req: str):
        got = chat_store.claim_chat_request(self.conn, user, req)
        expected = (user, req) not in self.model_claimed
        assert got is expected
        self.model_claimed.add((user, req))

    @invariant()
    def histories_isolated_per_user_and_conversation(self):
        for user in ("alice", "bob"):
            for conv in range(5):
                actual = [
                    (row["role"], row["content"])
                    for row in chat_store.get_chat_history(self.conn, user, conv)
                ]
                assert actual == self.model_msgs.get((user, conv), [])


TestChatStoreIsolation = ChatStoreIsolationMachine.TestCase
TestChatStoreIsolation.settings = settings(max_examples=40, stateful_step_count=25, deadline=None)


@settings(max_examples=100, deadline=None)
@given(
    case_base=st.builds(
        lambda y, t, num: f"{y}{t}{num}",
        st.integers(min_value=2015, max_value=2025),
        st.sampled_from(["다", "도", "가단", "헌마"]),
        st.integers(min_value=100, max_value=9999),
    ),
    extra_digits=st.integers(min_value=10, max_value=99),
    space=st.sampled_from(["", " ", "\t", "\u00a0", "\u3000"]),
)
def test_prop_webapp_citation_guard_case_boundaries_and_spacing(case_base: str, extra_digits: int, space: str):
    """Traces CE4: truncated case numbers never pass via superstrings, and spaced numbers normalize cleanly."""
    longer = f"{case_base}{extra_digits}"
    assert citation_guard.unsupported_citations(f"대법원 {case_base} 판결", [f"대법원 {longer} 판결"]) == [case_base]
    # Split digits vs case type with horizontal space: e.g., 2023 다 1234 -> flagged cleanly as 2023다1234
    for i, ch in enumerate(case_base):
        if not ch.isdigit():
            split_idx = i
            break
    else:
        split_idx = 0
    spaced = f"{case_base[:split_idx]}{space}{case_base[split_idx:]}"
    assert citation_guard.unsupported_citations(spaced, ["관련 없는 근거"]) == [case_base]
    assert citation_guard.unsupported_citations(spaced, [longer]) == [case_base]
    assert citation_guard.unsupported_citations(spaced, [f"대법원 {case_base} 판결"]) == []


@settings(max_examples=75, deadline=None)
@given(
    generic_word=st.sampled_from(["법", "법령", "법률", "동법", "구법", "시행령", "규정"]),
    art=st.integers(min_value=1, max_value=200),
    law=st.sampled_from(["민법", "근로기준법", "주택임대차보호법"]),
)
def test_prop_webapp_citation_guard_generic_words_and_own_clauses(generic_word: str, art: int, law: str):
    """Traces 0d5ab6c & 80833a7: generic words drop law specificity; own_clauses only vouch bare articles."""
    assert citation_guard.unsupported_citations(f"{generic_word} 제{art}조", [f"제{art}조"]) == []
    assert citation_guard.unsupported_citations(f"{law} 제{art}조", ["무관"], own_clauses=[f"제{art}조"]) == [f"{law} 제{art}조"]
    assert citation_guard.unsupported_citations(f"제{art}조", ["무관"], own_clauses=[f"제{art}조"]) == []
