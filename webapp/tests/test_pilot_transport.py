"""Opt-in pilot transport and bounded rendering; no live model or retrieval."""
import json
import os
import unittest
from unittest import mock
import httpx
import legal_backend
from tests.support import chat, events as sse_events
from tests.test_chat_streaming import ChatStreamBase
from tests.test_legal_backend import SERVICE_TOKEN, WORKSPACE

_service_env = mock.patch.dict("os.environ", {"LEGAL_RAG__API__SERVICE_TOKEN": SERVICE_TOKEN})


def setUpModule():
    _service_env.start()


def tearDownModule():
    _service_env.stop()


WITHHELD = {"kind": "withheld", "withheld": {
    "reason_code": "evidence_gap", "known_facts": ["가상 계약의 중도 퇴거 조항"],
    "unresolved_items": ["종료 합의 여부"], "explanation": "결론을 보류합니다."},
    "answer": {"summary": "노출하면 안 되는 결론"}, "questions": ["다시 질문?"],
    "evidence": {"items": [{"source_id": "S1", "text": "not support"}]}}


class PilotRenderingTests(unittest.TestCase):
    def test_withheld_uses_only_bounded_details_and_no_cards(self):
        text, sources = legal_backend.render(WITHHELD)
        for value in ("결론을 보류합니다.", "evidence_gap", "가상 계약의 중도 퇴거 조항", "종료 합의 여부"):
            self.assertIn(value, text)
        self.assertNotIn("노출하면", text)
        self.assertEqual(sources, [])
        self.assertEqual(legal_backend.questions(WITHHELD), [])

    def test_answer_question_suppression(self):
        self.assertEqual(legal_backend.questions({"kind": "answer", "suppress_followup_questions": True,
            "answer": {"additional_information_needed": ["종료 합의 여부?"]}}), [])

    def test_transport_sends_identity_only_with_scope(self):
        sent = []
        def handler(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, text=json.dumps({"type": "response", "body": WITHHELD}) + "\n")
        scope = {"profile": "lease_review_v1", "matter_id": "fictional-lease-1", "issue_id": "rent-deduction"}
        with httpx.Client(transport=httpx.MockTransport(handler)) as client, mock.patch.object(legal_backend.httpx, "stream", client.stream):
            list(legal_backend.ask("http://127.0.0.1:8000", "q", "c", workspace=WORKSPACE, request_id="ignored"))
            list(legal_backend.ask("http://127.0.0.1:8000", "q", "c", workspace=WORKSPACE, policy_scope=scope, request_id="r1"))
        self.assertNotIn("request_id", sent[0])
        self.assertNotIn("policy_scope", sent[0])
        self.assertEqual(sent[1]["policy_scope"], scope)
        self.assertEqual(sent[1]["request_id"], "r1")


class PilotWebTests(ChatStreamBase):
    def post_pilot(self, payload, backend=None, url="http://legal:8000"):
        ask = backend if isinstance(backend, mock.Mock) else mock.Mock(
            side_effect=backend if isinstance(backend, Exception) else None,
            return_value=[{"type": "response", "body": WITHHELD if backend is None else backend}],
        )
        self.ask = ask
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": url}), \
                mock.patch.object(self.app_module.legal_backend, "ask", ask):
            response = self.client.post("/chat", json={"pilot": True, **payload}, buffered=True)
        return response, sse_events(response)

    def test_default_post_does_not_opt_in_even_with_uploaded_documents(self):
        self.as_browser("pilot-default")
        with mock.patch.object(self.app_module, "_case_documents", return_value=[{"name": "실제 계약", "text": "실제 자료"}]):
            self.collect(WITHHELD, query="message=계약 검토")
        self.assertNotIn("policy_scope", self.ask.call_args.kwargs)

    def test_opt_in_replaces_uploads_and_keeps_request_identity_on_retry(self):
        self.as_browser("pilot-explicit")
        payload = {"message": "이 특약 설명", "issue_id": "clause-explanation", "request_id": "pilot-r1"}
        with mock.patch.object(self.app_module, "_case_documents", side_effect=AssertionError("must not use uploads")):
            response, events = self.post_pilot(payload, WITHHELD)
            first = self.ask.call_args
            replay_resp, replay_events = self.post_pilot(payload, WITHHELD)
        self.assertEqual((response.status_code, replay_resp.status_code), (200, 200))
        self.assertEqual(first.kwargs["request_id"], "pilot-r1")
        self.ask.assert_not_called()
        self.assertEqual(replay_events[0]["type"], "final_response")
        self.assertEqual(first.kwargs["policy_scope"], {"profile": "lease_review_v1", "matter_id": "fictional-lease-1", "issue_id": "clause-explanation"})
        self.assertIn("가상 주택 임대차계약", first.args[3][0]["text"])
        self.assertEqual(first.kwargs["pinned"], ())
        self.assertEqual(self.final(events)["sources"], [])
        self.assertFalse(any("근거 " in e.get("content", "") and "건 확인" in e.get("content", "") for e in events))

    def test_invalid_pilot_identity_is_rejected_before_history_write(self):
        self.as_browser("pilot-invalid")
        for payload in ({"pilot": True}, {"pilot": True, "issue_id": "other", "request_id": "r"},
                        {"pilot": True, "issue_id": "rent-deduction", "request_id": " "}):
            response = self.client.post("/chat", json={"message": "질문", **payload})
            self.assertEqual(response.status_code, 400)

    def test_nonanswers_do_not_claim_verified_sources(self):
        self.as_browser("pilot-status")
        for body in (WITHHELD, {"kind": "clarification", "questions": ["합의 여부?"]}, {"kind": "rejected"}):
            events = self.collect(body)
            self.assertFalse(any("근거 0건 확인" in e.get("content", "") for e in events))

    def test_pilot_identity_cannot_be_activated_by_get_or_a_different_consultation(self):
        self.as_browser("pilot-get")
        self.assertEqual(self.client.get("/chat?message=q&request_id=unknown").status_code, 405)
        self.post_pilot({"message": "q", "issue_id": "rent-deduction", "request_id": "r1"}, WITHHELD)
        with self.client.session_transaction() as stored:
            stored["conversation_epoch"] = 99
        second_resp, _ = self.post_pilot({"message": "q", "issue_id": "rent-deduction", "request_id": "r1"}, WITHHELD)
        self.assertEqual(second_resp.status_code, 200)
        # Separate consultation key means r1 does not collide across consultations.
        self.ask.assert_called_once()

    def test_default_post_clears_previous_pilot_activation(self):
        self.as_browser("pilot-clear")
        self.post_pilot({"message": "q", "issue_id": "rent-deduction", "request_id": "r1"}, WITHHELD)
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://legal:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "ask",
                                  mock.Mock(return_value=[{"type": "response", "body": {"kind": "rejected"}}])) as ask:
            resp = chat(self.client, "일반 질문")
            sse_events(resp)
        self.assertNotIn("policy_scope", ask.call_args.kwargs)

    def test_retry_does_not_charge_quota_call_backend_or_store_reply_twice(self):
        self.as_browser("pilot-retry-once")
        payload = {"message": "q", "issue_id": "rent-deduction", "request_id": "r1"}
        with mock.patch.object(self.app_module, "reserve_ai_request", wraps=self.app_module.reserve_ai_request) as quota:
            _, first = self.post_pilot(payload, WITHHELD)
            _, second = self.post_pilot(payload, WITHHELD)
            self.assertEqual(quota.call_count, 1)
            self.ask.assert_not_called()
        self.assertEqual(self.final(first), self.final(second))
        with self.app_module.app.test_request_context():
            rows = self.app_module.get_db().execute(
                "SELECT role FROM chat_history WHERE user_id=? ORDER BY id", ("pilot-retry-once",)).fetchall()
        self.assertEqual([row["role"] for row in rows], ["user", "assistant"])

    def test_changed_post_message_is_rejected_before_backend(self):
        self.as_browser("pilot-bound-message")
        self.post_pilot({"message": "original", "issue_id": "rent-deduction", "request_id": "r1"}, WITHHELD)
        response, _ = self.post_pilot({"message": "altered", "issue_id": "rent-deduction", "request_id": "r1"}, WITHHELD)
        self.assertEqual(response.status_code, 409)
        self.ask.assert_not_called()

    def test_duplicate_post_does_not_store_user_twice(self):
        self.as_browser("pilot-post-once")
        payload = {"message": "q", "pilot": True, "issue_id": "rent-deduction", "request_id": "r1"}
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://legal:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "ask",
                                  mock.Mock(return_value=[{"type": "response", "body": WITHHELD}])):
            self.assertEqual(self.client.post("/chat", json=payload, buffered=True).status_code, 200)
        self.assertEqual(self.client.post("/chat", json=payload, buffered=True).status_code, 200)
        self.assertEqual(self.client.post("/chat", json={**payload, "message": "changed"}, buffered=True).status_code, 409)
        with self.app_module.app.test_request_context():
            rows = self.app_module.get_chat_history_from_db("pilot-post-once", 0)
        self.assertEqual([row["role"] for row in rows], ["user", "assistant"])

    def test_disconnect_finishes_once_and_retry_replays_saved_result(self):
        self.as_browser("pilot-disconnect")
        payload = {"message": "q", "pilot": True, "issue_id": "rent-deduction", "request_id": "r1"}
        backend = mock.Mock(return_value=[{"type": "response", "body": WITHHELD}])
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://legal:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "ask", backend):
            response = self.client.post("/chat", json=payload, buffered=False)
            next(iter(response.response))
            response.close()
        self.assertEqual(backend.call_count, 1)
        _, replay = self.post_pilot({"message": "q", "issue_id": "rent-deduction", "request_id": "r1"}, WITHHELD)
        self.ask.assert_not_called()
        self.assertIn("결론을 보류합니다", self.final(replay)["chat_response"])

    def test_running_request_does_not_call_backend_again(self):
        self.as_browser("pilot-running")
        with self.app_module.app.app_context():
            db = self.app_module.get_db()
            with self.client.session_transaction() as stored:
                case_key = f"{self.app_module.SERVER_START}-{stored.get('conversation_epoch', 0)}"
            self.app_module.pilot_requests.submit(db, "pilot-running", case_key, "r1", "q", "rent-deduction", 0)
            self.app_module.pilot_requests.claim(db, "pilot-running", case_key, "r1")
        _, events = self.post_pilot({"message": "q", "issue_id": "rent-deduction", "request_id": "r1"}, WITHHELD)
        self.ask.assert_not_called()
        self.assertEqual(events[0]["error"], "policy_request_in_progress")

    def test_failed_web_request_is_cached_not_reexecuted(self):
        self.as_browser("pilot-error-cache")
        payload = {"message": "q", "issue_id": "rent-deduction", "request_id": "r1"}
        _, first = self.post_pilot(payload, legal_backend.LegalBackendUnavailable("test error"))
        _, second = self.post_pilot(payload, WITHHELD)
        self.ask.assert_not_called()
        self.assertEqual([e for e in first if e["type"] == "error"], [e for e in second if e["type"] == "error"])
