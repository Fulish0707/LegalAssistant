"""Tests for upload hardening, index_only ingestion, and POST /chat/stream cancellation."""

import io
import json
import os
from unittest import mock

from tests.test_chat_streaming import ChatStreamBase, STATUTE_ITEM, backend_answer


class HardeningTests(ChatStreamBase):
    def test_oversized_upload_returns_json_413(self):
        saved_max = self.app_module.app.config["MAX_CONTENT_LENGTH"]
        self.app_module.app.config["MAX_CONTENT_LENGTH"] = 16
        try:
            response = self.client.post(
                "/process_document_ocr",
                data={"file": (io.BytesIO(b"x" * 64), "big.txt"), "analysis_mode": "index_only"},
                content_type="multipart/form-data",
            )
        finally:
            self.app_module.app.config["MAX_CONTENT_LENGTH"] = saved_max

        self.assertEqual(response.status_code, 413)
        self.assertIn("error", response.json)

    def test_mismatched_file_signatures_are_rejected_before_extraction(self):
        bad_files = [
            ("fake.pdf", b"not-a-pdf"),
            ("fake.png", b"GIF89a"),
            ("fake.docx", b"not-a-zip"),
            ("binary.txt", b"hello\x00world"),
        ]
        with mock.patch.object(self.app_module, "get_chat_model", lambda: object()), mock.patch.object(
            self.app_module.llm_ocr, "extract_text_from_document", side_effect=AssertionError("must not extract")
        ):
            for name, content in bad_files:
                with self.subTest(name=name):
                    response = self.client.post(
                        "/process_document_ocr",
                        data={"file": (io.BytesIO(content), name), "analysis_mode": "index_only"},
                        content_type="multipart/form-data",
                    )
                    self.assertEqual((response.status_code, response.json), (422, {"error": "document_rejected"}))

    def test_index_only_ingests_without_llm_or_quota(self):
        self.as_browser("index-only-browser")
        captured = {}

        def fake_ingest(text, source_name, metadata=None, user_id=None):
            captured.update(text=text, source_name=source_name, metadata=metadata, user_id=user_id)
            return {"ok": True, "chunk_count": 2}

        with mock.patch.object(self.app_module, "get_chat_model", side_effect=AssertionError("must not load LLM")), \
                mock.patch.object(self.app_module, "reserve_ai_request", side_effect=AssertionError("must not charge quota")), \
                mock.patch.object(self.app_module, "ingest_text_to_vector_store", fake_ingest):
            response = self.client.post(
                "/process_document_ocr",
                data={"file": (io.BytesIO("임대차보증금 1억원".encode()), "lease.txt"), "analysis_mode": "index_only"},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["analysis_mode"], "index_only")
        self.assertEqual(response.json["knowledge_base"]["chunk_count"], 2)
        self.assertEqual(captured["source_name"], "lease.txt")
        self.assertEqual(captured["metadata"]["analysis_mode"], "index_only")
        self.assertEqual(captured["user_id"], "index-only-browser")

    def test_post_chat_stream_validates_stores_and_streams(self):
        self.as_browser("post-stream-browser")
        self.assertEqual(self.client.post("/chat/stream", json={}).status_code, 400)
        self.assertEqual(self.client.post("/chat/stream", json={"message": "q", "pilot": True}).status_code, 400)
        self.assertEqual(self.client.post("/chat/stream", json={"message": "가" * 4001}).status_code, 400)

        ask = mock.Mock(return_value=[
            {"type": "stage", "stage": "search"},
            {"type": "response", "body": backend_answer("보증금을 청구할 수 있습니다(S1).", items=[STATUTE_ITEM])},
        ])
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://legal:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "ask", ask):
            response = self.client.post("/chat/stream", json={"message": "보증금 반환 문의", "request_id": "h" * 32}, buffered=True)
            body = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
        kinds = [e["type"] for e in events]
        self.assertIn("thought", kinds)
        self.assertIn("final_response", kinds)
        self.assertEqual(events[-1]["type"], "stream_end")
        with self.app_module.app.app_context():
            history = self.app_module.get_chat_history_from_db("post-stream-browser")
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])

    def test_post_chat_stream_cancels_backend_on_disconnect(self):
        self.as_browser("post-cancel-browser")
        state = {"closed": False, "iterations": 0}

        def slow_backend(*_args, **_kwargs):
            try:
                state["iterations"] += 1
                yield {"type": "stage", "stage": "search"}
                state["iterations"] += 1
                yield {"type": "stage", "stage": "write"}
                state["iterations"] += 1
                yield {"type": "response", "body": backend_answer()}
            finally:
                state["closed"] = True

        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://legal:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "ask", slow_backend):
            response = self.client.post("/chat/stream", json={"message": "해고 문의", "request_id": "c" * 32}, buffered=False)
            it = iter(response.response)
            next(it)  # "질문 확인 중"
            next(it)  # "법령·판례 검색 중" from slow_backend
            response.close()

        self.assertTrue(state["closed"])
        self.assertEqual(state["iterations"], 1)

    def test_post_chat_cancel_requires_csrf_and_cancels_workspace(self):
        self.as_browser("cancel-route-browser")
        self.assertEqual(self.client.post("/chat/cancel", without_csrf=True).status_code, 403)
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://127.0.0.1:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "cancel_remote", return_value=True) as cancel_remote, \
                mock.patch.object(self.app_module.legal_backend, "cancel_workspace", return_value=True) as cancel_local:
            response = self.client.post("/chat/cancel")
        self.assertEqual((response.status_code, response.json), (200, {"ok": True}))
        cancel_remote.assert_called_once_with("http://127.0.0.1:8000", "cancel-route-browser")
        cancel_local.assert_called_once_with("cancel-route-browser")

    def test_turn_cancelled_does_not_store_backend_down_error(self):
        self.as_browser("cancelled-history-browser")
        ask = mock.Mock(side_effect=self.app_module.legal_backend.TurnCancelled())
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://legal:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "ask", ask):
            response = self.client.post("/chat/stream", json={"message": "해고 문의", "request_id": "d" * 32}, buffered=True)
        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertNotIn('"error"', body)
        self.assertNotIn('"stream_end"', body)
        with self.app_module.app.app_context():
            history = self.app_module.get_chat_history_from_db("cancelled-history-browser")
        self.assertEqual([m["role"] for m in history], ["user"])

    def test_double_cancel_keeps_cancelling_state_until_turn_unregisters(self):
        from threading import Event

        token = Event()
        self.app_module._register_turn("double-cancel-browser", token)
        try:
            with mock.patch.object(self.app_module.legal_backend, "cancel_workspace", side_effect=[True, False]):
                self.assertTrue(self.app_module._cancel_active_turn("double-cancel-browser"))
                self.assertTrue(self.app_module._has_cancelling())
                # Second call (e.g. from socket disconnect watcher) must not clear cancelling state prematurely.
                self.assertTrue(self.app_module._cancel_active_turn("double-cancel-browser"))
                self.assertTrue(self.app_module._has_cancelling())
        finally:
            self.app_module._unregister_turn("double-cancel-browser", token)
        self.assertFalse(self.app_module._has_cancelling())

    def test_exhausted_stream_releases_slot_even_without_response_close(self):
        self.as_browser("exhausted-stream-browser")
        with mock.patch.dict(os.environ, {"LEGAL_RAG_URL": "http://legal:8000"}), \
                mock.patch.object(self.app_module.legal_backend, "ask",
                                  return_value=iter([{"type": "response", "body": backend_answer()}])):
            response = self.client.post(
                "/chat/stream",
                json={"message": "해고 문의", "request_id": "e" * 32},
                buffered=False,
            )
            chunks = list(response.response)
            self.assertTrue(any(b"final_response" in chunk for chunk in chunks))
            # Do NOT call response.close() — simulating Werkzeug skipping close on ConnectionResetError.
            self.assertFalse(self.app_module._has_cancelling())
            self.assertEqual(self.app_module._active_turns, {})
            acquired = self.app_module._conversation_slots.acquire(blocking=False)
            self.assertTrue(acquired)
            if acquired:
                self.app_module._conversation_slots.release()
