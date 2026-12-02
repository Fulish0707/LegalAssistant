"""SSE generators for normal and pilot chat turns."""

import json
import logging
import os

from chat_replies import (
    LEGAL_BACKEND_DOWN,
    LEGAL_BACKEND_UNSET,
    MESSAGE_MAX_CHARS,
    MESSAGE_TOO_LONG,
    PILOT_DOCUMENT,
    fixed_reply,
    sse_event,
    stream_event,
)
import chat_store
from citation_guard import annotate_figures, annotate_unsupported, named_citations, unsupported_citations


def pilot_stream(stream, pilot, *, get_db, user_id, conversation, pilot_requests_mod):
    """Persist the terminal event and history once, before delivery; finish after disconnect."""
    disconnected = False
    finished = False
    try:
        for line in stream:
            event = json.loads(line[len("data: "):])
            if event["type"] in ("final_response", "error") and not finished:
                pilot_requests_mod.finish(get_db(), user_id, pilot["key"], pilot["request_id"], conversation, event)
                finished = True
            if not disconnected:
                try:
                    yield line
                except GeneratorExit:
                    disconnected = True
    finally:
        if not finished:
            pilot_requests_mod.finish(
                get_db(), user_id, pilot["key"], pilot["request_id"], conversation,
                {"type": "error", "content": "파일럿 요청 처리가 중단되었습니다."},
            )


def generate_legal_response_stream(
    user_input,
    *,
    user_id,
    conversation,
    legal_conversation_id,
    get_db,
    reserve_ai_request,
    case_documents,
    pinned_case,
    legal_backend_mod,
    pilot=None,
    cancel_on_disconnect=False,
    on_finish=None,
):
    """Stream a chat turn as SSE events; legal_rag's /v1/chat/stream writes the answer."""
    class _NeverCancelled(Exception):
        pass

    turn_cancelled = getattr(legal_backend_mod, "TurnCancelled", _NeverCancelled)
    left = False  # the browser closed the stream during the draft
    try:
        legal_rag_url = os.getenv("LEGAL_RAG_URL", "").strip()
        if not legal_rag_url:
            yield sse_event({"type": "error", "content": LEGAL_BACKEND_UNSET})
            return

        if len(user_input) > MESSAGE_MAX_CHARS:
            yield sse_event({"type": "error", "content": MESSAGE_TOO_LONG})
            return

        # POST /chat stored this message before the stream began, so an earlier turn makes more than one.
        fixed = None if pilot else fixed_reply(user_input, len(chat_store.get_chat_history(get_db(), user_id, conversation)) > 1)
        if fixed is None:
            # A canned reply calls no model, so only a real turn uses the daily quota.
            quota_result = reserve_ai_request()
            if not quota_result.allowed:
                yield sse_event({
                    "type": "error",
                    "content": "Daily AI request quota exceeded.",
                    "error": "daily_ai_quota_exceeded",
                    "limit": quota_result.limit,
                })
                return
            yield sse_event({"type": "thought", "content": "질문 확인 중"})
            documents = [dict(PILOT_DOCUMENT)] if pilot else case_documents(user_input)
            if documents:
                yield sse_event({"type": "thought", "content": f"사건 자료 {len(documents)}건 참고"})
            case = None if pilot else pinned_case()
            if case:
                yield sse_event({"type": "thought", "content": f"붙인 판례 참고: {case['title']}"})
            body = None
            policy_kwargs = (
                {"policy_scope": {"profile": "lease_review_v1", "matter_id": "fictional-lease-1",
                                  "issue_id": pilot["issue_id"]}, "request_id": pilot["request_id"]}
                if pilot else {}
            )
            for event in legal_backend_mod.ask(
                legal_rag_url, user_input, legal_conversation_id, documents,
                pinned=[case["chunk_id"]] if case else (), workspace=user_id, **policy_kwargs,
            ):
                if event["type"] == "response":
                    body = event["body"]
                elif not left:
                    try:
                        yield sse_event(stream_event(event))
                    except GeneratorExit:
                        left = True
                        if cancel_on_disconnect:
                            return
                        # Finish without sending so a reload mid-turn still stores the reply.
            chat_response, sources = legal_backend_mod.render(body, documents)
            questions = legal_backend_mod.questions(body)
            if not left:
                status = {
                    "withheld": "판단 보류 · 미해결 사항 확인",
                    "clarification": "추가 사실 확인 필요",
                    "rejected": "답변 근거 확인 불가",
                }.get(body.get("kind"), f"근거 {len(sources)}건 확인")
                yield sse_event({"type": "thought", "content": status})
            document_citations = [citation for d in documents for citation in named_citations(d["text"])]
            evidence_texts = [user_input, *document_citations, *body.get("prior_refs", [])] + legal_backend_mod.evidence_texts(body)
            missing = unsupported_citations(chat_response, evidence_texts, own_clauses=[d["text"] for d in documents])
            chat_response = annotate_figures(annotate_unsupported(chat_response, missing))
        else:
            chat_response, sources, questions = fixed, [], []

        if not pilot:
            chat_store.add_chat_message(get_db(), user_id, "assistant", chat_response, conversation, sources)
        if left:
            return
        yield sse_event({
            "type": "final_response",
            "chat_response": chat_response,
            "sources": sources,
            "questions": questions,
        })

    except GeneratorExit:
        left = True
        return
    except turn_cancelled:
        left = True
        return
    except legal_backend_mod.LegalBackendUnavailable as error:
        # Type names only: an exception's text can quote the user's message or a document.
        logging.error("legal_rag /v1/chat is unavailable (%s)", error.__cause__ and type(error.__cause__).__name__)
        if not pilot:
            chat_store.add_chat_message(get_db(), user_id, "assistant", LEGAL_BACKEND_DOWN, conversation)
        if not left:
            yield sse_event({"type": "error", "content": LEGAL_BACKEND_DOWN})
    except Exception as error:
        logging.error("Chat processing failed (%s)", type(error).__name__)
        error_response_content = "An error occurred while processing your request. Please check server logs."
        if not pilot:
            chat_store.add_chat_message(get_db(), user_id, "assistant", error_response_content, conversation)
        if not left:
            yield sse_event({"type": "error", "content": error_response_content})
    finally:
        if on_finish is not None:
            on_finish()
        if not left:
            yield sse_event({"type": "stream_end"})
