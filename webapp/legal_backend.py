"""Client for legal_rag's /v1/chat/stream, which writes the web chat's answers.

The service retrieves, generates with its configured model (LEGAL_RAG__LLM__BACKEND)
and verifies citations; this module only calls it and turns the structured response
into the chat text and source cards the front end shows.
"""

import ipaddress
import json
import os
import re
import socket
import threading
from urllib.parse import urlsplit

import httpx

# A turn with one regeneration measured up to 45 s (2026-10-05); the first request
# after a start also loads the reranker. httpx applies it to each read: in a streamed
# turn the longest gap is before the first draft line (analysis and search come first).
TIMEOUT = 180.0
QUOTE_CHARS = 400

REJECTED_TEXT = (
    "근거를 확인할 수 없어 답변을 제공하지 못했습니다. "
    "질문을 더 구체적으로 적어 주시거나, 국가법령정보센터(law.go.kr)에서 직접 확인해 주세요."
)
CLARIFY_TEXT = "정확히 안내하려면 다음 내용을 알려 주세요."

# Anything that is neither a statute nor an interpretation is case-like.
_KIND_LABELS = {
    "statute": "법령",
    "legal_interpretation": "해석례",
    "admin_interpretation": "해석례",
}
# Header fields that name a source; Type, Section and Section role describe it instead.
_LABEL_FIELDS = ("Law", "Article", "Paragraph", "Court", "Authority", "Case number", "Reference number", "Decision date")
# The model writes a source as S1, [S1] or [LEGAL SOURCE S1], alone or as a parenthesised list;
# a passage of the user's own file is D1 or [USER DOCUMENT D1].
_SOURCE_ID = re.compile(r"\[?(?:LEGAL SOURCE |USER DOCUMENT )?(?<![A-Za-z0-9])([SD]\d+)(?![A-Za-z0-9])\]?")
DOCUMENT_KIND = "내 문서"
_SOURCE_GROUP = re.compile(r"\(\s*(%s(?:\s*,\s*%s)*)\s*\)" % (_SOURCE_ID.pattern, _SOURCE_ID.pattern))
_USER_DOC_CUE = re.compile(
    r"(?:제공된|올린|올리신|제출한|제출하신|첨부한|첨부하신|사용자의|사용자)\s*(?:자료|문서|계약서|통지서|합의서|판결문)"
)
_DATE_TOKEN = re.compile(r"(\d{4})\s*[년.\-/]\s*(\d{1,2})\s*[월.\-/]\s*(\d{1,2})\s*일?")
_CLAUSE_TOKEN = re.compile(r"(?<![가-힣A-Za-z0-9])(제\s*\d+\s*조(?:\s*의\s*\d+)?)")
_PCT_TOKEN = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _money_values(text):
    values = set()
    for match in re.finditer(r"(\d+(?:,\d{3})+|\d+)\s*원", text):
        raw = match.group(1).replace(",", "")
        if raw.isdigit() and int(raw) >= 1000:
            values.add(int(raw))
    for match in re.finditer(
        r"(?:(\d+(?:\.\d+)?)\s*억\s*)?(?:(?:(\d+)\s*천\s*)?(\d+(?:,\d{3})*|\d+)?\s*만\s*)?(?:(\d+)\s*천\s*)?원",
        text,
    ):
        eok, ch_man, man, ch_won = match.groups()
        if not any((eok, ch_man, man, ch_won)):
            continue
        total = 0
        if eok:
            total += int(float(eok) * 100_000_000)
        if ch_man:
            total += int(ch_man) * 10_000_000
        if man:
            total += int(man.replace(",", "")) * 10_000
        if ch_won:
            total += int(ch_won) * 1_000
        if total >= 1000:
            values.add(total)
    return values


def _fact_tokens(text):
    tokens = set()
    for y, m, d in _DATE_TOKEN.findall(text):
        tokens.add(("date", int(y), int(m), int(d)))
    for clause in _CLAUSE_TOKEN.findall(text):
        tokens.add(("clause", re.sub(r"\s+", "", clause)))
    for pct in _PCT_TOKEN.findall(text):
        tokens.add(("pct", pct.rstrip("0").rstrip(".") if "." in pct else pct))
    for won in _money_values(text):
        tokens.add(("money", won))
    return tokens


def _document_referenced_in_prose(prose, document):
    """Return True when `prose` cues an uploaded `document` AND matches at least one factual token."""
    doc_text = document.get("text") or ""
    if not prose or not doc_text:
        return False
    stem = os.path.splitext(os.path.basename(document.get("name") or ""))[0].strip()
    has_cue = bool(_USER_DOC_CUE.search(prose)) or (len(stem) >= 3 and stem in prose)
    if not has_cue:
        return False
    return bool(_fact_tokens(prose) & _fact_tokens(doc_text))


class LegalBackendUnavailable(Exception):
    """The service could not be reached or did not return a chat response."""


def is_loopback_url(value):
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or not parsed.hostname:
        return False
    if parsed.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        return False


def _headers(base_url, workspace):
    """The service token and the browser's workspace id. The service trusts the workspace only from
    a caller holding the token (src/legal_rag/api/security.py)."""
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password or not parsed.hostname:
        raise LegalBackendUnavailable("invalid_service_url")
    if not is_loopback_url(base_url) and parsed.scheme != "https":
        raise LegalBackendUnavailable("service_tls_required")
    token = os.getenv("LEGAL_RAG__API__SERVICE_TOKEN", "")
    if len(token) < 32 or token.startswith("replace-"):
        raise LegalBackendUnavailable("service_auth_not_configured")
    return {"Authorization": "Bearer " + token, "X-Workspace-ID": workspace}


def forget(base_url, workspace, conversation_id=None):
    """Delete the turns the service keeps for this browser's workspace: of one conversation, or all."""
    try:
        response = httpx.delete(base_url.rstrip("/") + "/v1/workspace/conversations",
                                params={"conversation_id": conversation_id} if conversation_id else None,
                                headers=_headers(base_url, workspace), timeout=TIMEOUT)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise LegalBackendUnavailable("history_delete_failed") from error


_active_lock = threading.Lock()
_active_streams = {}


class TurnCancelled(Exception):
    """Raised when an active browser turn is cancelled by client disconnect or Stop."""


def has_active_workspace(workspace):
    """Return True if any non-pilot `/v1/chat/stream` call is active for `workspace`."""
    with _active_lock:
        return bool(_active_streams.get(workspace))


def _shutdown_response_socket(response):
    """Interrupt blocking socket reads inside `response.iter_lines()` on Linux."""
    cur = getattr(response, "stream", None)
    for _ in range(8):
        if isinstance(cur, socket.socket):
            try:
                cur.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return
        nxt = None
        for attr in ("_sock", "_network_stream", "_connection", "_httpcore_stream", "_stream"):
            val = getattr(cur, attr, None)
            if val is not None and val is not cur:
                nxt = val
                break
        if nxt is None:
            return
        cur = nxt


def cancel_workspace(workspace):
    """Abort any non-pilot upstream `/v1/chat/stream` calls owned by `workspace`."""
    with _active_lock:
        active = list(_active_streams.get(workspace, ()))
    for response, flag in active:
        flag.set()
        _shutdown_response_socket(response)
        try:
            response.close()
        except Exception:
            pass
    return bool(active)


def cancel_remote(base_url, workspace):
    """Best-effort synchronous cancel notification to `legal_rag` before Turn 2 arrives."""
    try:
        response = httpx.post(base_url.rstrip("/") + "/v1/workspace/cancel",
                              headers=_headers(base_url, workspace), timeout=2.0)
        if response.status_code == 200:
            return bool(response.json().get("cancelled"))
        return False
    except Exception:
        return False


def ask(base_url, message, conversation_id, documents=(), pinned=(), *, workspace, policy_scope=None, request_id=None):
    """One chat turn, read as it streams. Yields the service's {"type": "stage" | "draft" | "draft_reset"}
    events, then {"type": "response", "body": <the /v1/chat body>}.
    `documents` are passages of the user's own files: [{name, text, ...}].
    `pinned` are ids of passages the user chose to ask about; the service puts them first in the evidence."""
    endpoint = base_url.rstrip("/") + "/v1/chat/stream"
    payload = {"message": message, "conversation_id": conversation_id}
    if policy_scope is not None:
        payload.update(policy_scope=policy_scope, request_id=request_id)
    if documents:
        # legal_rag refuses a name over 200 characters (UserDocument in src/legal_rag/schemas/evidence.py).
        payload["user_documents"] = [{"name": document["name"][:200], "text": document["text"]} for document in documents]
    if pinned:
        payload["pinned_chunk_ids"] = list(pinned)
    cancel_flag = threading.Event() if policy_scope is None else None
    try:
        with httpx.stream("POST", endpoint, json=payload, headers=_headers(base_url, workspace), timeout=TIMEOUT) as response:
            response.raise_for_status()
            entry = (response, cancel_flag) if cancel_flag is not None else None
            if entry is not None:
                with _active_lock:
                    _active_streams.setdefault(workspace, set()).add(entry)
            try:
                for line in response.iter_lines():
                    if cancel_flag is not None and cancel_flag.is_set():
                        raise TurnCancelled()
                    if not line:
                        continue
                    event = json.loads(line)
                    if event["type"] == "error":
                        raise LegalBackendUnavailable("the service failed the turn")
                    yield event
                    if event["type"] == "response":
                        return
            finally:
                if entry is not None:
                    with _active_lock:
                        bucket = _active_streams.get(workspace)
                        if bucket is not None:
                            bucket.discard(entry)
                            if not bucket:
                                _active_streams.pop(workspace, None)
    except TurnCancelled:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as error:
        if cancel_flag is not None and cancel_flag.is_set():
            raise TurnCancelled() from error
        raise LegalBackendUnavailable("chat_service_failed") from error
    if cancel_flag is not None and cancel_flag.is_set():
        raise TurnCancelled()
    raise LegalBackendUnavailable("the stream ended without an answer")


def _read(base_url, path, shape, workspace, **params):
    """A GET to the service, passed through `shape`; None when the service answers 404."""
    try:
        response = httpx.get(base_url.rstrip("/") + path, params=params, headers=_headers(base_url, workspace), timeout=TIMEOUT)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return shape(response.json())
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise LegalBackendUnavailable(f"lookup_failed ({type(error).__name__})") from error


def document(base_url, chunk_id, *, workspace):
    """The whole document that holds a cited chunk, or None if not indexed: {before, cited, after}.

    The text is cut here: the service counts characters as Python does, and a browser counts a rare
    character outside the basic plane as two.
    """
    def cut(body):
        text, start, end = body["text"], body["cited_start"], body["cited_end"]
        return {"before": text[:start], "cited": text[start:end], "after": text[end:]}

    return _read(base_url, "/v1/document", cut, workspace, chunk_id=chunk_id)


def law(base_url, name, *, workspace):
    """One law's articles in order, or None if no such law: {name, articles: [{article, title, text, chunk_id}]}."""
    return _read(base_url, "/v1/law", lambda body: {"name": body["name"], "articles": body["articles"]}, workspace, name=name)


# The reranker scores 20 passages; the service keeps the best one of each case.
CASE_SEARCH_K = 20
# "광주고등법원-2014나2029": the civil and IP corpora name a case only in its document id.
_COURT_ID = re.compile(r"^(?P<court>[^-\d]+)-(?P<number>\d+[가-힣]+\d+)(?:-\d+)?$")
_DATE = re.compile(r"(\d{4})\D{1,3}(\d{1,2})\D{1,3}(\d{1,2})")


def _case_card(hit, labels, statutes):
    chunk = hit["chunk"]
    metadata = chunk.get("metadata") or {}
    named = _COURT_ID.match(chunk["document_id"])
    court = metadata.get("court") or metadata.get("authority") or (named and named["court"])
    number = metadata.get("case_number") or (named and named["number"])
    decided = _DATE.search(str(metadata.get("decision_date") or (metadata.get("original") or {}).get("date") or ""))
    return {
        "title": " ".join(part for part in (court, number) if part) or labels.get(chunk["document_id"])
                 or f"{_kind(chunk)} (법원·사건번호 미기재)",
        "subject": (chunk.get("title") or "").strip(),
        "date": "{}.{:0>2}.{:0>2}".format(*decided.groups()) if decided else "",
        "kind": _kind(chunk),
        "quote": (chunk.get("text") or "").strip()[:QUOTE_CHARS],
        "score": hit.get("score"),
        "chunk_id": chunk["id"],
        # The articles this case's text cites; the page groups the results by them.
        "statutes": [{"law": ref["law"], "article": ref["article"], "paragraph": ref.get("paragraph")}
                     for ref in statutes.get(chunk["document_id"], [])],
    }


def search_cases(base_url, query, *, workspace):
    """Cases closest to `query`, one card per case, best first, each with the articles it cites."""
    try:
        response = httpx.post(base_url.rstrip("/") + "/v1/cases", json={"query": query, "k": CASE_SEARCH_K},
                              headers=_headers(base_url, workspace), timeout=TIMEOUT)
        response.raise_for_status()
        body = response.json()
        return [_case_card(hit, body.get("labels") or {}, body.get("statutes") or {}) for hit in body["hits"]]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise LegalBackendUnavailable(f"case_search_failed ({type(error).__name__})") from error


def _numbered(text, numbers):
    """Replace the model's source ids (S1, S2) with the sources panel's numbers."""
    def one(match):
        source_id = match.group(1)
        return f"[{numbers[source_id]}]" if source_id in numbers else match.group(0)

    text = _SOURCE_GROUP.sub(lambda group: "".join(one(match) for match in _SOURCE_ID.finditer(group.group(1))), text)
    return _SOURCE_ID.sub(one, text)


def _kind(item):
    return _KIND_LABELS.get(item.get("document_type"), "판례")


def _label(item):
    header = dict(item.get("header") or {})
    named = _COURT_ID.match(item.get("document_id") or "")
    if named and header.get("Type") == "Case" and not header.get("Case number"):
        header.update({"Court": header.get("Court") or named["court"], "Case number": named["number"]})
    label = " ".join(dict.fromkeys(header[field] for field in _LABEL_FIELDS if header.get(field)))
    # Chunks often start mid-sentence, so the text is no substitute for a missing name.
    return label or f"{_kind(item)} (법원·사건번호 미기재)"


def evidence_texts(body):
    """Each evidence block in full, header values then text, for checks on the shown answer."""
    items = (body.get("evidence") or {}).get("items") or []
    return [" ".join([*map(str, (item.get("header") or {}).values()), item.get("text") or ""]) for item in items]


def questions(body):
    """What the turn asks the user: the facts an answer still needs, or a clarification's questions."""
    if body.get("kind") == "withheld" or body.get("suppress_followup_questions"):
        return []
    if body.get("kind") == "clarification":
        return list(body.get("questions") or [])
    if body.get("kind") == "answer":
        # The model sometimes writes a statement here ("...해야 합니다."); it cannot be answered.
        needed = (body.get("answer") or {}).get("additional_information_needed") or []
        return [item for item in needed if not re.search(r"다\.?$", item.strip())]
    return []


def _bullets(heading, items):
    return [heading + "\n" + "\n".join(f"- {item}" for item in items)] if items else []


def render(body, documents=()):
    """(chat text, [{source, quote, kind, score, chunk_id}]) for a /v1/chat response body.

    `documents` are the user's passages sent with the turn, in the order sent (D1, D2, ...).
    """
    kind = body.get("kind")
    if kind == "withheld":
        details = body.get("withheld") or {}
        parts = ["판단 보류", details.get("explanation") or "확인되지 않은 내용이 있어 결론을 보류합니다."]
        if details.get("reason_code"):
            parts.append("보류 사유: " + details["reason_code"])
        parts += _bullets("확인된 사실", details.get("known_facts"))
        parts += _bullets("미해결 사항·판단의 한계", details.get("unresolved_items"))
        return "\n\n".join(parts), []
    if kind == "clarification":
        return CLARIFY_TEXT + "\n" + "\n".join(f"- {question}" for question in body.get("questions") or []), []
    answer = body.get("answer")
    if kind != "answer" or not answer:
        return REJECTED_TEXT, []

    parts = [answer.get("summary") or "", answer.get("analysis") or ""]
    parts += _bullets("취할 수 있는 조치", answer.get("possible_actions"))
    parts += _bullets("추가로 확인이 필요한 사실", answer.get("additional_information_needed"))
    if answer.get("uncertainty"):
        parts.append("불확실한 점\n" + answer["uncertainty"])
    prose = "\n\n".join(part.strip() for part in parts if part.strip())

    # Show only what the answer relies on: a decline or an out-of-scope question still retrieves
    # five chunks, and cards for them would read as support.
    cited = {citation.get("source_id") for citation in answer.get("citations") or []}
    cited |= set(_SOURCE_ID.findall(prose))
    items = [item for item in (body.get("evidence") or {}).get("items") or [] if item.get("source_id") in cited]
    used = [
        (f"D{number}", document)
        for number, document in enumerate(documents, 1)
        if f"D{number}" in cited or _document_referenced_in_prose(prose, document)
    ]
    numbers = {source_id: position for position, source_id in
               enumerate([*(item["source_id"] for item in items), *(source_id for source_id, _ in used)], 1)}
    text = _numbered(prose, numbers)

    sources = [
        {
            "source": _label(item),
            "quote": (item.get("text") or "").strip()[:QUOTE_CHARS],
            "kind": _kind(item),
            "score": item.get("score"),
            # The card shows an excerpt; the reader asks for the whole document by this id.
            "chunk_id": item.get("chunk_id"),
        }
        for item in items
    ] + [
        {"source": document["name"], "quote": document["text"].strip()[:QUOTE_CHARS], "kind": DOCUMENT_KIND, "score": document.get("score")}
        for _, document in used
    ]
    return text, sources
