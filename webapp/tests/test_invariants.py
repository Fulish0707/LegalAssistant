"""Invariant tests for concurrency slot conservation, monotonic IDs, and pinned case eviction."""

import unittest

from flask import Flask

import consultation_helpers
import turn_control


class InvariantTests(unittest.TestCase):
    def test_limited_work_and_releasing_stream_conserve_semaphore_slots(self):
        """Semaphore slots must return to initial capacity after normal exit, exceptions, or early close."""
        from threading import BoundedSemaphore

        slots = BoundedSemaphore(2)
        app = Flask(__name__)

        ok_handler = turn_control.limited_work(lambda: "ok", slots=slots)
        with app.test_request_context("/ok"):
            self.assertEqual(ok_handler().get_data(as_text=True), "ok")
        self.assertEqual(slots._value, 2)

        def boom():
            raise RuntimeError("boom")

        boom_handler = turn_control.limited_work(boom, slots=slots)
        with app.test_request_context("/boom"):
            with self.assertRaises(RuntimeError):
                boom_handler()
        self.assertEqual(slots._value, 2)

        self.assertTrue(slots.acquire(blocking=False))
        stream = turn_control.releasing_stream((x for x in ("1", "2")), slots.release)
        self.assertEqual(next(stream), "1")
        stream.close()
        self.assertEqual(slots._value, 2)

        self.assertTrue(slots.acquire(blocking=False))

        def failing_gen():
            yield "first"
            raise ValueError("stream error")

        stream2 = turn_control.releasing_stream(failing_gen(), slots.release)
        self.assertEqual(next(stream2), "first")
        with self.assertRaises(ValueError):
            next(stream2)
        self.assertEqual(slots._value, 2)

    def test_open_new_conversation_never_reuses_deleted_epochs(self):
        """Traces f73086a: monotonic epoch persists even when DB rows are deleted between opens."""
        app = Flask(__name__)
        app.secret_key = "test-secret-key-0123456789abcdef0123456789abcdef"
        stored = []

        def fake_get_conversations(_user_id):
            return list(stored)

        with app.test_request_context("/"):
            from flask import session

            session["user_id"] = "user-a"
            seen_epochs = set()
            for step in range(25):
                consultation_helpers.open_new_conversation(get_conversations=fake_get_conversations)
                ep = session["conversation_epoch"]
                self.assertNotIn(ep, seen_epochs)
                seen_epochs.add(ep)
                stored.append({"id": ep})
                if step % 2 == 0 and stored:
                    stored.pop()  # delete just-added conversation row
            self.assertEqual(len(seen_epochs), 25)

    def test_pinned_case_keeps_latest_capacity_in_recency_order(self):
        """Traces d0a953c: keep most recently attached cases across epoch numbers sorting lexicographically wrong."""
        app = Flask(__name__)
        app.secret_key = "test-secret-key-0123456789abcdef0123456789abcdef"
        with app.test_request_context("/"):
            from flask import session

            session["user_id"] = "user-a"
            for epoch in range(1, 15):
                session["conversation_epoch"] = epoch
                consultation_helpers.attach_pinned_case("srv1", f"chunk-{epoch}", f"Title {epoch}")
            self.assertEqual(len(session["cases"]), consultation_helpers.PINNED_CASES_KEPT)
            kept_epochs = [int(k.split("-")[-1]) for k, _ in session["cases"]]
            self.assertEqual(kept_epochs, list(range(15 - consultation_helpers.PINNED_CASES_KEPT, 15)))

    def test_claim_chat_request_commits_and_blocks_repeated_duplicates(self):
        """CE6: repeated duplicate collisions must never roll back the original request claim."""
        import tempfile
        from pathlib import Path
        import chat_store

        with tempfile.TemporaryDirectory() as tmpdir:
            conn = chat_store.open_connection(str(Path(tmpdir) / "chat.sqlite"))
            try:
                chat_store.ensure_database_schema(conn)
                results = [chat_store.claim_chat_request(conn, "u1", "req-0001") for _ in range(3)]
                self.assertEqual(results, [True, False, False])
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
