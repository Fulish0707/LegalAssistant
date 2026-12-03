"""Session consultation state, case-pinning, and backend lookup helpers."""

import os

from flask import jsonify, session

from chat_replies import LEGAL_BACKEND_UNSET

CASE_DOCUMENT_LIMIT = min(int(os.getenv("CASE_DOCUMENT_LIMIT", "3")), 3)
CASE_DOCUMENT_CHARS = int(os.getenv("CASE_DOCUMENT_CHARS", "1000"))
CASE_DOCUMENT_MIN_SCORE = float(os.getenv("CASE_DOCUMENT_MIN_SCORE", "0.25"))
FOLLOW_UP_CHARS = 12
PINNED_CASES_KEPT = 8


def conversation_epoch():
    """Return the active consultation number for this browser session."""
    return session.get("conversation_epoch", 0)


def legal_conversation_id(server_start):
    """Build the backend conversation id scoped to browser, server start, and epoch."""
    return f"{session['user_id']}-{server_start}-{conversation_epoch()}"


def case_key(server_start):
    """Build the session-cookie key for a consultation's attached case."""
    return f"{server_start}-{conversation_epoch()}"


def open_new_conversation(*, get_conversations):
    """Advance to an unused consultation epoch so deleted history cannot collide."""
    held = [conversation["id"] for conversation in get_conversations(session["user_id"])]
    session["conversation_epoch"] = session["conversation_top"] = max(
        [session.get("conversation_top", 0), conversation_epoch(), *held]
    ) + 1


def pinned_case(server_start):
    """Return `{chunk_id, title}` attached to the open consultation, or None."""
    return dict(session.get("cases") or []).get(case_key(server_start))


def chat_state(server_start, *, get_history, get_sources, get_conversations):
    """Build the JSON payload expected by the chat UI."""
    user_id = session["user_id"]
    conv = conversation_epoch()
    return {
        "chat_history": get_history(user_id, conv),
        "sources": get_sources(user_id, conv),
        "case": pinned_case(server_start),
        "conversation": conv,
        "conversations": get_conversations(user_id),
    }


def document_query(user_input, *, get_history):
    """Join short follow-ups with the previous user message before document search."""
    if len("".join(user_input.split())) > FOLLOW_UP_CHARS:
        return user_input
    asked = [turn["content"] for turn in get_history(session["user_id"], conversation_epoch()) if turn["role"] == "user"]
    if asked and asked[-1] == user_input:  # POST /chat stored this message before the stream began
        asked.pop()
    return f"{asked[-1]}\n{user_input}" if asked else user_input


def case_documents(user_input, *, search_kb, get_history):
    """Return up to three uploaded-document passages relevant to `user_input`."""
    found = search_kb(session["user_id"], document_query(user_input, get_history=get_history), k=CASE_DOCUMENT_LIMIT)
    return [
        {"name": hit["source"], "text": hit["quote"][:CASE_DOCUMENT_CHARS], "score": hit["score"]}
        for hit in found.get("results", [])
        if hit.get("quote") and hit["score"] >= CASE_DOCUMENT_MIN_SCORE
    ]


def attach_pinned_case(server_start, chunk_id, title):
    """Attach or detach a pinned case on the open consultation cookie."""
    cases = {key: value for key, value in dict(session.get("cases") or []).items() if key.startswith(server_start + "-")}
    cases.pop(case_key(server_start), None)
    if isinstance(chunk_id, str) and chunk_id.strip():
        cases[case_key(server_start)] = {"chunk_id": chunk_id.strip()[:512], "title": str(title or "").strip()[:200]}
    # A list of pairs, oldest first: the session cookie sorts a dict's keys, and "-10" sorts before "-2".
    session["cases"] = list(cases.items())[-PINNED_CASES_KEPT:]


def from_legal_backend(lookup, asked, missing, *, legal_backend_mod, logger):
    """Run `lookup(url, asked, workspace=...)` against `LEGAL_RAG_URL` and format HTTP errors."""
    legal_rag_url = os.getenv("LEGAL_RAG_URL", "").strip()
    asked = (asked or "").strip()
    if not asked:
        return jsonify({"error": "Nothing was asked for."}), 400
    if not legal_rag_url:
        return jsonify({"error": LEGAL_BACKEND_UNSET}), 503
    try:
        found = lookup(legal_rag_url, asked, workspace=session["user_id"])
    except legal_backend_mod.LegalBackendUnavailable as error:
        logger.error("Legal corpus lookup failed (%s)", error)
        return jsonify({"error": "법률 답변 서비스에 연결할 수 없습니다."}), 502
    if found is None:
        return jsonify({"error": missing}), 404
    return jsonify(found)
