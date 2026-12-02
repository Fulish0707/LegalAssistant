"""The service boundary: only the web service, holding the shared token, may call /v1, and every
conversation is kept under the workspace the web service names."""

import json

from fastapi.testclient import TestClient

from legal_rag.api import create_app
from legal_rag.api.security import conversation_key
from legal_rag.llm import FakeChatModel
from legal_rag.rag.conversation import InMemoryConversationStore
from legal_rag.schemas import Confidence, LegalAnswer, QueryAnalysis
from tests.legal_rag.integration.test_api import SERVICE_TOKEN, WORKSPACE, _client, auth, secured

OTHER = "workspace-bbbbbbbbbbbb"
PLAIN = LegalAnswer(summary="일반적인 안내입니다.", analysis="일반적인 절차만 설명합니다.", confidence=Confidence.low)


def _model(turns=4):
    return FakeChatModel({"QueryAnalysis": [QueryAnalysis() for _ in range(turns * 3)],
                          "LegalAnswer": [PLAIN for _ in range(turns * 7)]})


def test_without_a_configured_token_every_v1_route_is_closed_and_health_stays_open(indexed):
    settings, _, retriever = indexed
    client = TestClient(create_app(settings=settings, retriever=retriever), headers=auth())
    assert client.post("/v1/search", json={"query": "보증금", "k": 1}).status_code == 503
    assert client.get("/v1/law", params={"name": "민법"}).status_code == 503
    assert client.get("/health").status_code == 200


def test_a_caller_needs_the_token_and_a_well_formed_workspace(indexed):
    client = _client(indexed, FakeChatModel({}))
    search = {"query": "보증금", "k": 1}
    assert client.post("/v1/search", json=search).status_code == 200
    assert client.post("/v1/search", json=search, headers={"Authorization": "Bearer " + "x" * 40}).status_code == 401
    assert client.post("/v1/search", json=search, headers={"X-Workspace-ID": ""}).status_code == 400
    assert client.post("/v1/search", json=search, headers={"X-Workspace-ID": "../../other-workspace"}).status_code == 400
    for path, params in (("/v1/document", {"chunk_id": "x"}), ("/v1/law", {"name": "민법"})):
        assert client.get(path, params=params, headers={"Authorization": ""}).status_code == 401
    assert client.post("/v1/cases", json={"query": "보증금"}, headers={"Authorization": ""}).status_code == 401
    assert client.delete("/v1/workspace/conversations", headers={"Authorization": ""}).status_code == 401


def test_the_same_conversation_id_in_two_workspaces_keeps_two_histories(indexed):
    store = InMemoryConversationStore()
    client = _client(indexed, _model(), store=store)
    message = {"message": "보증금을 못 받았어요", "conversation_id": "c1"}
    assert client.post("/v1/chat", json=message).json()["conversation_id"] == "c1"
    assert client.post("/v1/chat", json=message, headers={"X-Workspace-ID": OTHER}).json()["conversation_id"] == "c1"
    mine, theirs = (conversation_key(owner, "c1") for owner in _owners(client, WORKSPACE, OTHER))
    assert mine != theirs
    assert len(store.get(mine).turns) == 2 and len(store.get(theirs).turns) == 2

    assert client.delete("/v1/workspace/conversations").json() == {"ok": True}
    assert store.get(mine).turns == [] and len(store.get(theirs).turns) == 2


def test_the_stream_route_keys_turns_by_workspace_and_frees_its_slot(indexed):
    store = InMemoryConversationStore()
    client = _client(indexed, _model(), store=store)
    for _ in range(2):  # one admission slot: a slot kept after the first turn would refuse the second (429)
        with client.stream("POST", "/v1/chat/stream", json={"message": "보증금 반환", "conversation_id": "s1"}) as response:
            assert response.status_code == 200
            events = [json.loads(line) for line in response.iter_lines() if line]
        assert events[-1]["type"] == "response" and events[-1]["body"]["conversation_id"] == "s1"
    (owner,) = _owners(client, WORKSPACE)
    assert len(store.get(conversation_key(owner, "s1")).turns) == 4
    assert store.get("s1").turns == []


def test_traces_are_sent_only_when_the_operator_allows_them(indexed):
    client = _client(indexed, _model(), allow_trace=False)
    assert client.post("/v1/chat", json={"message": "보증금", "include_trace": True}).status_code == 403
    assert client.post("/v1/chat", json={"message": "보증금"}).status_code == 200


def test_the_body_limit_admits_the_largest_valid_chat_and_refuses_more(indexed):
    client = _client(indexed, _model())
    # ASCII JSON escapes every Hangul syllable as \uXXXX: six bytes a character.
    largest = {"message": "가" * 4000, "user_documents": [{"name": "계약서", "text": "나" * 4000} for _ in range(3)]}
    body = json.dumps(largest, ensure_ascii=True).encode()
    assert len(body) > 90_000
    sent = client.post("/v1/chat", content=body, headers={"Content-Type": "application/json"})
    assert sent.status_code != 413
    assert client.post("/v1/chat", content=b"{" + b" " * 200_000 + b"}",
                       headers={"Content-Type": "application/json"}).status_code == 413


def test_a_workspace_is_rate_limited(indexed):
    client = _client(indexed, FakeChatModel({}), requests_per_minute=2)
    search = {"query": "보증금", "k": 1}
    assert [client.post("/v1/search", json=search).status_code for _ in range(3)] == [200, 200, 429]
    assert client.post("/v1/search", json=search, headers={"X-Workspace-ID": OTHER}).status_code == 200


def test_a_full_workspace_is_refused_not_evicted(indexed, monkeypatch):
    store = InMemoryConversationStore()
    monkeypatch.setattr(store, "has_capacity", lambda prefix, needed=2: False)
    client = _client(indexed, _model(), store=store)
    assert client.post("/v1/chat", json={"message": "보증금"}).status_code == 429


def test_remote_models_are_refused_unless_allowed(indexed):
    settings, _, retriever = indexed
    remote = secured(settings.model_copy(update={"llm": settings.llm.model_copy(update={"base_url": "https://models.example"})}))
    client = TestClient(create_app(settings=remote, retriever=retriever), headers=auth())
    assert client.post("/v1/search", json={"query": "보증금", "k": 1}).status_code == 503
    assert client.post("/v1/cases", json={"query": "보증금", "k": 1}).status_code == 503
    plain_http = secured(settings.model_copy(update={"llm": settings.llm.model_copy(update={"base_url": "http://models.example"})}),
                         allow_external_models=True)
    client = TestClient(create_app(settings=plain_http, retriever=retriever), headers=auth())
    assert client.post("/v1/search", json={"query": "보증금", "k": 1}).json() == {"detail": "model_tls_required"}


def test_read_routes_mask_internal_errors(indexed, monkeypatch):
    settings, _, retriever = indexed
    monkeypatch.setattr(retriever, "retrieve", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("secret_internal_detail")))
    client = TestClient(create_app(settings=secured(settings), retriever=retriever), headers=auth(),
                        raise_server_exceptions=False)
    for path in ("/v1/search", "/v1/cases"):
        response = client.post(path, json={"query": "보증금", "k": 1})
        assert response.status_code == 500
        assert response.json() == {"detail": "service_processing_failed"}


def _run_asgi_disconnect(app, payload, on_first_body):
    import asyncio

    body_bytes = json.dumps(payload).encode()
    headers = [(k.lower().encode(), v.encode()) for k, v in auth().items()]
    headers.append((b"content-type", b"application/json"))
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "path": "/v1/chat/stream", "raw_path": b"/v1/chat/stream",
             "root_path": "", "scheme": "http", "query_string": b"", "headers": headers}

    async def driver():
        disconnect = asyncio.Event()
        sent_body = False
        first_chunk = asyncio.Event()
        statuses = []

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            if msg["type"] == "http.response.start":
                statuses.append(msg["status"])
            elif msg["type"] == "http.response.body" and msg.get("body"):
                first_chunk.set()

        task = asyncio.create_task(app(scope, receive, send))
        await asyncio.wait_for(first_chunk.wait(), timeout=2.0)
        on_first_body()
        disconnect.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert statuses == [200]

    asyncio.run(driver())


def test_disconnect_on_stream_cancels_worker_and_frees_slot(indexed):
    import threading
    import time
    from types import SimpleNamespace
    from legal_rag.llm.cancel import check_cancelled
    from legal_rag.schemas import ChatResponse, EvidenceBundle

    settings, _, retriever = indexed
    store = InMemoryConversationStore()
    started = threading.Event()
    cancelled = threading.Event()
    calls = {"n": 0}

    def handle(message, *, conversation_id, on_stage=None, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            if on_stage:
                on_stage("analyze")
            started.set()
            deadline = time.monotonic() + 3.0
            try:
                while time.monotonic() < deadline:
                    check_cancelled()
                    time.sleep(0.01)
            except BaseException:
                cancelled.set()
                raise
        return ChatResponse(kind="answer", conversation_id=conversation_id,
                            answer=PLAIN, evidence=EvidenceBundle())

    app = create_app(settings=secured(settings), retriever=retriever,
                     orchestrator=SimpleNamespace(handle=handle, store=store))
    _run_asgi_disconnect(app, {"message": "보증금"}, lambda: started.wait(2.0))
    assert cancelled.wait(2.0), "worker did not receive TurnCancelled on client disconnect"
    with TestClient(app, headers=auth()) as client:
        follow_up = client.post("/v1/chat/stream", json={"message": "다시 묻기"})
        assert follow_up.status_code == 200
        events = [json.loads(line) for line in follow_up.text.splitlines() if line]
        assert events[-1]["type"] == "response"


def test_pilot_stream_disconnect_still_completes(indexed):
    import threading
    from types import SimpleNamespace
    from legal_rag.llm.cancel import active_cancel
    from legal_rag.schemas import ChatResponse, EvidenceBundle

    settings, _, retriever = indexed
    store = InMemoryConversationStore()
    started = threading.Event()
    proceed = threading.Event()
    finished = threading.Event()
    saw_cancel_event = []

    def handle(message, *, conversation_id, on_stage=None, **_kwargs):
        saw_cancel_event.append(active_cancel())
        if on_stage:
            on_stage("analyze")
        started.set()
        assert proceed.wait(2.0)
        finished.set()
        return ChatResponse(kind="answer", conversation_id=conversation_id,
                            answer=PLAIN, evidence=EvidenceBundle())

    app = create_app(settings=secured(settings), retriever=retriever,
                     orchestrator=SimpleNamespace(handle=handle, store=store))
    scope = {"profile": "lease_review_v1", "matter_id": "fictional-lease-1", "issue_id": "rent-deduction"}
    _run_asgi_disconnect(
        app,
        {"message": "q", "conversation_id": "pilot-c1", "policy_scope": scope, "request_id": "pilot-keep-alive"},
        lambda: started.wait(2.0),
    )
    assert not finished.is_set()
    proceed.set()
    assert finished.wait(2.0)
    assert saw_cancel_event == [None]


def test_workspace_cancel_endpoint_cancels_active_stream_and_ignores_pilot(indexed):
    import queue
    import threading
    import time
    from types import SimpleNamespace
    from legal_rag.llm.cancel import check_cancelled
    from legal_rag.schemas import ChatResponse, EvidenceBundle

    settings, _, retriever = indexed
    store = InMemoryConversationStore()
    started = threading.Event()
    cancelled = threading.Event()
    calls = {"n": 0}

    def handle(message, *, conversation_id, on_stage=None, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            if on_stage:
                on_stage("analyze")
            started.set()
            deadline = time.monotonic() + 3.0
            try:
                while time.monotonic() < deadline:
                    check_cancelled()
                    time.sleep(0.01)
            except BaseException:
                cancelled.set()
                raise
        return ChatResponse(kind="answer", conversation_id=conversation_id,
                            answer=PLAIN, evidence=EvidenceBundle())

    app = create_app(settings=secured(settings), retriever=retriever,
                     orchestrator=SimpleNamespace(handle=handle, store=store))
    stream_out: queue.Queue = queue.Queue()

    def stream_turn_one():
        with TestClient(app, headers=auth()) as c1:
            with c1.stream("POST", "/v1/chat/stream", json={"message": "보증금"}) as resp:
                for line in resp.iter_lines():
                    if line:
                        stream_out.put(line)

    t1 = threading.Thread(target=stream_turn_one, daemon=True)
    t1.start()
    assert started.wait(2.0)

    with TestClient(app, headers=auth()) as client:
        # Cancel via explicit endpoint without closing the stream socket first.
        cancel_res = client.post("/v1/workspace/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json() == {"ok": True, "cancelled": True}
        assert cancelled.wait(2.0)
        follow_up = client.post("/v1/chat/stream", json={"message": "다시 묻기"})
        assert follow_up.status_code == 200
        events = [json.loads(line) for line in follow_up.text.splitlines() if line]
        assert events[-1]["type"] == "response"
    t1.join(timeout=2.0)

    # Pilot streams are not registered for workspace cancellation.
    pilot_started = threading.Event()
    pilot_proceed = threading.Event()
    pilot_done = threading.Event()

    def pilot_handle(message, *, conversation_id, on_stage=None, **_kwargs):
        if on_stage:
            on_stage("analyze")
        pilot_started.set()
        assert pilot_proceed.wait(2.0)
        pilot_done.set()
        return ChatResponse(kind="answer", conversation_id=conversation_id,
                            answer=PLAIN, evidence=EvidenceBundle())

    pilot_app = create_app(settings=secured(settings), retriever=retriever,
                           orchestrator=SimpleNamespace(handle=pilot_handle, store=store))
    scope = {"profile": "lease_review_v1", "matter_id": "fictional-lease-1", "issue_id": "rent-deduction"}

    def run_pilot():
        with TestClient(pilot_app, headers=auth()) as cp:
            cp.post("/v1/chat/stream", json={"message": "q", "conversation_id": "pilot-c2",
                                            "policy_scope": scope, "request_id": "pilot-cancel-ignore"})

    tp = threading.Thread(target=run_pilot, daemon=True)
    tp.start()
    assert pilot_started.wait(2.0)
    with TestClient(pilot_app, headers=auth()) as client:
        cancel_pilot = client.post("/v1/workspace/cancel")
        assert cancel_pilot.status_code == 200
        assert cancel_pilot.json() == {"ok": True, "cancelled": False}
    pilot_proceed.set()
    assert pilot_done.wait(2.0)
    tp.join(timeout=2.0)


def _owners(client, *workspaces):
    """The store prefix the service derives for each workspace header."""
    security = client.app.state.security
    return [security.authenticate(_Request(workspace)) for workspace in workspaces]


class _Request:
    def __init__(self, workspace):
        self.headers = {"Authorization": f"Bearer {SERVICE_TOKEN}", "X-Workspace-ID": workspace}
