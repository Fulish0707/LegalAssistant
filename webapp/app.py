from dotenv import load_dotenv

# Load environment variables before importing project modules: library modules no
# longer call load_dotenv() themselves.
load_dotenv()

from flask import Flask, abort, g, jsonify, make_response, render_template, request, Response, session, stream_with_context
from langchain_config import (
    ingest_text_to_vector_store,
    get_knowledge_base_status,
    clear_knowledge_base,
    search_knowledge_base,
    delete_knowledge_base_source,
    tracing_status,
)
from functools import wraps
import logging
import select
import socket
from threading import BoundedSemaphore, Event, Lock, Thread

from chat_replies import (
    CHAT_ROWS_PER_BROWSER,
    CONSULTATION_NOT_DELETED,
    LEGAL_BACKEND_DOWN,
    LEGAL_BACKEND_UNSET,
    MESSAGE_MAX_CHARS,
    MESSAGE_TOO_LONG,
    PILOT_ISSUES,
    fixed_reply as _fixed_reply,
    sse_event as _sse,
    stream_event as _stream_event,
)
import chat_store
from chat_store import ensure_database_schema
import chat_stream as chat_streaming
from document_security import DocumentRejected, validate_upload
import legal_backend
import pilot_requests
import re
import os
import secrets
import tempfile
import requests
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix
from web_security import check_browser_request, csrf_token, public_error, require_text, reserve_burst, security_headers
from quota import (
    DAILY_AI_REQUEST_LIMIT,
    QuotaResult,
    client_ip_from_request,
    guest_ip_identity,
    reserve_daily_quota,
)


try:
    import llm_ocr
except ModuleNotFoundError:
    llm_ocr = None

from llm_prompt import prompt as main_chat_prompt_template
from llm_model import describe_configuration, get_chat_model

# Disable Flask's default request logging for cleaner output if not needed
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR) # or logging.INFO for more details

app = Flask(__name__)
app_environment = os.getenv("APP_ENV", os.getenv("FLASK_ENV", "production")).lower()
is_local_environment = app_environment in {"development", "local", "testing"}
secret_key = os.getenv("SECRET_KEY")
if not secret_key:
    if not is_local_environment:
        raise RuntimeError("SECRET_KEY must be configured outside development, local, or testing environments.")
    secret_key = secrets.token_urlsafe(48)

if len(secret_key) < 32 or secret_key.startswith("replace-"):
    raise RuntimeError("SECRET_KEY must be a random secret of at least 32 characters.")

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(26 * 1024 * 1024)))
app.config.update(
    SECRET_KEY=secret_key,
    MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
    MAX_FORM_MEMORY_SIZE=128 * 1024,
    MAX_FORM_PARTS=12,
    TRUSTED_HOSTS=[host.strip() for host in os.getenv("TRUSTED_HOSTS", "localhost,127.0.0.1,[::1]").split(",") if host.strip()],
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=not is_local_environment,
    QUOTA_IP_SALT=os.getenv("QUOTA_IP_SALT"),
    DAILY_AI_REQUEST_LIMIT=int(os.getenv("DAILY_AI_REQUEST_LIMIT", str(DAILY_AI_REQUEST_LIMIT))),
    # Requests a minute one client IP may send to the routes that do work (control_request_rate).
    REQUEST_BURST_LIMIT=int(os.getenv("REQUEST_BURST_LIMIT", "30")),
)
app.config["QUOTA_IP_SALT"] = app.config["QUOTA_IP_SALT"] or secret_key
if len(app.config["QUOTA_IP_SALT"]) < 32 or app.config["QUOTA_IP_SALT"].startswith("replace-"):
    raise RuntimeError("QUOTA_IP_SALT must be random and at least 32 characters, or unset.")
trusted_proxy_count = int(os.getenv("TRUSTED_PROXY_COUNT", "0"))
if trusted_proxy_count not in {0, 1}:
    raise RuntimeError("TRUSTED_PROXY_COUNT must be 0 or 1.")
if trusted_proxy_count:
    # Trust only the scheme from an explicitly configured, restricted proxy hop.
    # IP quotas continue to use the direct peer; the proxy must enforce client budgets.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=0, x_proto=trusted_proxy_count,
                          x_host=0, x_port=0, x_prefix=0)


@app.before_request
def establish_anonymous_user():
    """Give every browser one opaque workspace id, carried in the signed cookie.

    This is the only identity in the app: SQL rows, vector filters and the
    legal_rag conversation id all key on it. Nothing submitted by the
    client -- query string, JSON, headers, or the old account cookie keys --
    can pick a different owner.
    """
    if "user_id" not in session:
        session["user_id"] = secrets.token_urlsafe(32)
    # Obsolete keys from the removed Google sign-in are dropped rather than
    # honoured: an old account cookie never recovers that account's records.
    for key in ("authenticated_user_id", "account_email", "auth_next", "oidc_nonce"):
        session.pop(key, None)
    check_browser_request()

# Data folders stay at the repository root, whatever directory the app is started from:
# a relative path, from .env or the default, is resolved there and not in the working directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_FILE = os.getenv("APP_STATE_DB", "sqlite_db/app_state.db") # Define DB_FILE before use
if DB_FILE:
    DB_FILE = os.path.join(REPO_ROOT, DB_FILE)
db_dir = os.path.dirname(DB_FILE)
if db_dir:
    os.makedirs(db_dir, exist_ok=True)

with app.app_context():
    conn = chat_store.open_connection(DB_FILE)
    ensure_database_schema(conn)
    conn.close()


# --- Database Setup and Utility Functions ---
def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = chat_store.open_connection(DB_FILE)
    return db


@app.teardown_appcontext
def close_connection(exception):
    # Popped, not only closed: a streamed /chat response runs after the view's context is torn down
    # (stream_with_context), and must open its own connection rather than reuse the closed one.
    db = g.pop('_database', None)
    if db is not None:
        db.close()


def init_db():
    print("Attempting to initialize database...")
    with app.app_context():
        ensure_database_schema(get_db())
        print("Database initialized successfully.")


def get_chat_history_from_db(user_id, conversation=0):
    return chat_store.get_chat_history(get_db(), user_id, conversation)


def add_chat_message_to_db(user_id, role, content, conversation=0, sources=None):
    chat_store.add_chat_message(get_db(), user_id, role, content, conversation, sources)


def get_latest_sources_from_db(user_id, conversation=0):
    return chat_store.get_latest_sources(get_db(), user_id, conversation)


def get_conversations_from_db(user_id):
    return chat_store.get_conversations(get_db(), user_id)


def clear_all_chat_history():
    """Forget every browser's consultations. The server does this each time it starts."""
    with app.app_context():
        chat_store.clear_all_history(get_db())


def clear_chat_history_in_db(user_id):
    chat_store.clear_user_history(get_db(), user_id)
    print("Chat history cleared for the active browser workspace.")


def reserve_ai_request():
    """Reserve one daily AI request for the direct peer's salted IP identity."""
    client_ip = client_ip_from_request(request)
    return reserve_daily_quota(
        get_db(),
        "guest_ip",
        guest_ip_identity(client_ip, app.config["QUOTA_IP_SALT"]),
        limit=app.config["DAILY_AI_REQUEST_LIMIT"],
    )


def quota_exceeded_response(result: QuotaResult):
    return jsonify({
        "error": "daily_ai_quota_exceeded",
        "limit": result.limit,
        "remaining": result.remaining,
    }), 429


# Controls apply before expensive work. Only the direct peer defines an IP budget.
_work_slots = BoundedSemaphore(2)
_conversation_slots = BoundedSemaphore(1)
_upload_slots = BoundedSemaphore(1)
_cancelling_lock = Lock()
_active_turns = {}
_cancelling_turns = set()


def _register_turn(user_id, token):
    with _cancelling_lock:
        _active_turns.setdefault(user_id, set()).add(token)


def _unregister_turn(user_id, token):
    with _cancelling_lock:
        bucket = _active_turns.get(user_id)
        if bucket is not None:
            bucket.discard(token)
            if not bucket:
                _active_turns.pop(user_id, None)
        _cancelling_turns.discard(token)


def _has_cancelling():
    with _cancelling_lock:
        return bool(_cancelling_turns)


def _cancel_active_turn(user_id):
    with _cancelling_lock:
        turns = list(_active_turns.get(user_id, ()))
        for token in turns:
            _cancelling_turns.add(token)
    legal_rag_url = os.getenv("LEGAL_RAG_URL", "").strip()
    remote = legal_backend.cancel_remote(legal_rag_url, user_id) if legal_rag_url else False
    local = legal_backend.cancel_workspace(user_id)
    return bool(turns) or local or remote


def _watch_client_disconnect(environ, user_id, done):
    sock = environ.get("werkzeug.socket") or getattr(getattr(environ.get("wsgi.input"), "raw", None), "_sock", None)
    if not isinstance(sock, socket.socket):
        return
    try:
        if sock.fileno() < 0:
            return
    except Exception:
        return

    def watch():
        try:
            while not done.is_set():
                if sock.fileno() < 0:
                    if not done.is_set():
                        _cancel_active_turn(user_id)
                    return
                readable, _, _ = select.select([sock], [], [], 0.05)
                if done.is_set():
                    return
                if not readable:
                    continue
                try:
                    peeked = sock.recv(1, socket.MSG_PEEK)
                except OSError:
                    peeked = b""
                if peeked == b"":
                    if not done.is_set():
                        _cancel_active_turn(user_id)
                    return
        except Exception:
            pass

    Thread(target=watch, daemon=True).start()


def _releasing_stream(iterable, release_fn):
    try:
        for chunk in iterable:
            yield chunk
    finally:
        if hasattr(iterable, "close"):
            try:
                iterable.close()
            except Exception:
                pass
        release_fn()


def limited_work(function, slots=_work_slots, *, grace_check=None):
    @wraps(function)
    def guarded(*args, **kwargs):
        acquired = slots.acquire(timeout=5.0) if (grace_check and grace_check()) else slots.acquire(blocking=False)
        if not acquired:
            abort(429, description="service_busy")

        release_lock = Lock()
        released = False
        turn_info = None

        def release_once(info=None):
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            target = info if info is not None else turn_info
            slots.release()
            if target is not None:
                _unregister_turn(*target)

        try:
            response = make_response(function(*args, **kwargs))
            turn_info = getattr(g, "_cancellable_turn", None)
        except BaseException:
            release_once(getattr(g, "_cancellable_turn", None))
            raise
        if response.is_streamed:
            response.response = _releasing_stream(response.response, release_once)
            response.call_on_close(release_once)
        else:
            release_once(turn_info)
        return response
    return guarded


def conversation_work(function):
    return limited_work(function, _conversation_slots, grace_check=_has_cancelling)


def upload_work(function):
    return limited_work(function, _upload_slots)


def json_object():
    if request.content_length and request.content_length > 32768:
        abort(413)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        abort(400, description="invalid_input")
    return data


@app.before_request
def control_request_rate():
    if request.method in {"POST", "DELETE", "PUT", "PATCH"} and request.endpoint != "process_document_ocr":
        request.max_content_length = 32768
    if request.endpoint in {"chat", "chat_stream", "process_document_ocr", "search_knowledge_base_route"} and tracing_status()["enabled"]:
        abort(403, description="external_tracing_disabled")
    if request.endpoint in {"chat", "chat_stream", "process_document_ocr", "knowledge_base_status_route",
                            "clear_knowledge_base_route", "search_knowledge_base_route",
                            "delete_knowledge_base_source_route", "clear_chat_history_endpoint",
                            "legal_source", "law", "case_search"}:
        identity = guest_ip_identity(client_ip_from_request(request), app.config["QUOTA_IP_SALT"])
        if not reserve_burst(get_db(), identity, limit=app.config["REQUEST_BURST_LIMIT"]):
            abort(429, description="rate_limit_exceeded")


app.after_request(security_headers)
app.register_error_handler(HTTPException, public_error)
app.register_error_handler(500, public_error)


# --- Flask Routes ---

def _conversation():
    """The number of the consultation this browser has open."""
    return session.get("conversation_epoch", 0)


# Changes with every start of this server. Consultations are forgotten at a start, and a browser
# keeps its consultation number in its cookie, so the number alone would reach turns legal_rag
# still remembers from before.
SERVER_START = secrets.token_hex(4)


def _legal_conversation_id():
    return f"{session['user_id']}-{SERVER_START}-{_conversation()}"


def _case_key():
    return f"{SERVER_START}-{_conversation()}"


def _open_new_conversation():
    """Open a number this browser has never used: legal_rag still remembers the turns of deleted ones."""
    held = [conversation["id"] for conversation in get_conversations_from_db(session["user_id"])]
    session["conversation_epoch"] = session["conversation_top"] = \
        max([session.get("conversation_top", 0), _conversation(), *held]) + 1


def _pinned_case():
    """The case attached to the open consultation, or None: {chunk_id, title}."""
    return dict(session.get("cases") or []).get(_case_key())


def _chat_state():
    """What the chat page shows: the open consultation's messages, its sources, and consultations."""
    user_id = session["user_id"]
    return {"chat_history": get_chat_history_from_db(user_id, _conversation()),
            "sources": get_latest_sources_from_db(user_id, _conversation()),
            "case": _pinned_case(),
            "conversation": _conversation(),
            "conversations": get_conversations_from_db(user_id)}


CASE_DOCUMENT_LIMIT = min(int(os.getenv("CASE_DOCUMENT_LIMIT", "3")), 3)
CASE_DOCUMENT_CHARS = int(os.getenv("CASE_DOCUMENT_CHARS", "1000"))
CASE_DOCUMENT_MIN_SCORE = float(os.getenv("CASE_DOCUMENT_MIN_SCORE", "0.25"))
FOLLOW_UP_CHARS = 12


def _document_query(user_input):
    if len("".join(user_input.split())) > FOLLOW_UP_CHARS:
        return user_input
    asked = [turn["content"] for turn in get_chat_history_from_db(session["user_id"], _conversation()) if turn["role"] == "user"]
    if asked and asked[-1] == user_input:  # POST /chat stored this message before the stream began
        asked.pop()
    return f"{asked[-1]}\n{user_input}" if asked else user_input


def _case_documents(user_input):
    """Passages of this browser's uploaded files that are closest to the message."""
    found = search_knowledge_base(session["user_id"], _document_query(user_input), k=CASE_DOCUMENT_LIMIT)
    return [{"name": hit["source"], "text": hit["quote"][:CASE_DOCUMENT_CHARS], "score": hit["score"]}
            for hit in found.get("results", []) if hit.get("quote") and hit["score"] >= CASE_DOCUMENT_MIN_SCORE]


def _pilot_stream(stream, pilot):
    return chat_streaming.pilot_stream(
        stream, pilot, get_db=get_db, user_id=session["user_id"],
        conversation=_conversation(), pilot_requests_mod=pilot_requests,
    )


def _generate_legal_response_stream(user_input, pilot=None, cancel_on_disconnect=False, on_finish=None):
    return chat_streaming.generate_legal_response_stream(
        user_input,
        user_id=session["user_id"],
        conversation=_conversation(),
        legal_conversation_id=_legal_conversation_id(),
        get_db=get_db,
        reserve_ai_request=reserve_ai_request,
        case_documents=_case_documents,
        pinned_case=_pinned_case,
        legal_backend_mod=legal_backend,
        pilot=pilot,
        cancel_on_disconnect=cancel_on_disconnect,
        on_finish=on_finish,
    )


@app.route('/')
@app.route('/chatbot.html')
def index():
    return render_template('page.html', title='상담', script='lc-chat.js')


@app.route('/documents.html')
def documents_page():
    return render_template('page.html', title='사건 자료', script='lc-docs.js')


@app.route('/cases.html')
def cases_page():
    return render_template('page.html', title='판례 검색', script='lc-cases.js')

LLM_PROBE_TIMEOUT_SECONDS = 1.0


def probe_llm_reachable():
    """Is the local LLM server actually answering?

    get_chat_model() builds a ChatOllama unconditionally -- no key, no
    connection -- so llm_configured reports True with Ollama stopped. This is the
    only field that can tell the difference. Opt-in via ?probe=llm, short timeout,
    never raises. Returns None when reachability is not something we can answer:
    the probe was not requested, or the provider is a hosted API we do not ping.
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider != "ollama":
        return None
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=LLM_PROBE_TIMEOUT_SECONDS)
        return response.ok
    except Exception:
        return False


@app.route('/health', methods=['GET'])
def health():
    try:
        llm_available = get_chat_model() is not None
    except RuntimeError as error:  # a remote model URL without ALLOW_USER_DOCUMENT_EGRESS (llm_model._model_url)
        llm_available, refused = False, str(error)
    else:
        refused = None
    payload = {
        "status": "ok",
        "llm_configured": llm_available,
        "llm_provider": None,
        "embedding_provider": None,
        "collection": None,
        "llm_reachable": None,
        # Whether prompts and retrieved document text are being shipped to
        # LangSmith is an operational fact worth being able to check.
        "tracing": tracing_status(),
    }

    # An endpoint whose job is to make misconfiguration visible must not 500 on
    # misconfiguration: describe_configuration() raises on an unknown provider.
    try:
        payload.update(describe_configuration())
    except Exception as error:
        payload["configuration_error"] = str(error)

    if refused:
        payload["configuration_error"] = refused
    if request.args.get("probe") == "llm":
        payload["llm_reachable"] = probe_llm_reachable()

    return jsonify(payload)


def _parse_chat_message(data):
    """Validate chat JSON payload; returns `(user_input, None)` or `(None, error_response)`."""
    user_input = data.get('message')
    if isinstance(user_input, str) and len(user_input) > MESSAGE_MAX_CHARS:
        return None, (jsonify({"error": MESSAGE_TOO_LONG}), 400)
    return require_text(user_input, limit=MESSAGE_MAX_CHARS), None


def _normal_chat_stream(data, cancel_on_disconnect=False):
    user_input, err = _parse_chat_message(data)
    if err:
        return err
    request_id = require_text(data.get('request_id'), limit=64)
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", request_id):
        abort(400, description="invalid_input")
    user_id = session["user_id"]
    if chat_store.count_user_rows(get_db(), user_id) + 2 > CHAT_ROWS_PER_BROWSER:
        return jsonify({"error": "workspace_storage_limit"}), 429
    if not chat_store.claim_chat_request(get_db(), user_id, request_id):
        return jsonify({"error": "duplicate_request"}), 409
    add_chat_message_to_db(user_id, "user", user_input, _conversation())
    done = Event() if cancel_on_disconnect else None
    if done is not None:
        _register_turn(user_id, done)
        g._cancellable_turn = (user_id, done)
        _watch_client_disconnect(request.environ, user_id, done)
    return Response(stream_with_context(_generate_legal_response_stream(
                        user_input, cancel_on_disconnect=cancel_on_disconnect, on_finish=done.set if done else None)),
                    mimetype='text/event-stream', headers={"X-Accel-Buffering": "no"})


@app.route('/chat', methods=['POST'])
@conversation_work
def chat():
    """Store the message and stream the answer as server-sent events in the same response.

    One POST, so the CSRF header covers the turn; the message never travels in a URL. A request id
    the browser has used before is refused, so a resent request cannot run a turn twice.
    """
    data = json_object()
    if data.get("pilot") is True:
        user_input, err = _parse_chat_message(data)
        if err:
            return err
        request_id = data.get("request_id")
        if (data.get("issue_id") not in PILOT_ISSUES or not isinstance(request_id, str)
                or not request_id.strip() or len(request_id) > 128):
            return jsonify({"error": "파일럿 쟁점과 요청 식별자를 확인해 주세요."}), 400
        user_id = session["user_id"]
        try:
            pilot_requests.submit(get_db(), user_id, _case_key(), request_id,
                                  user_input, data["issue_id"], _conversation())
            pilot = pilot_requests.lookup(get_db(), user_id, _case_key(), request_id, user_input)
            replay = pilot_requests.claim(get_db(), user_id, _case_key(), request_id)
        except ValueError:
            return jsonify({"error": "같은 요청 식별자에 다른 내용을 사용할 수 없습니다."}), 409
        if replay is not None:
            return Response(_sse(replay) + _sse({"type": "stream_end"}),
                            mimetype='text/event-stream', headers={"X-Accel-Buffering": "no"})
        stream = _pilot_stream(_generate_legal_response_stream(user_input, pilot, cancel_on_disconnect=False), pilot)
        return Response(stream_with_context(stream), mimetype='text/event-stream', headers={"X-Accel-Buffering": "no"})

    return _normal_chat_stream(data, cancel_on_disconnect=False)


@app.route('/chat/stream', methods=['POST'])
@conversation_work
def chat_stream():
    """POST-based SSE alias for standard turns."""
    data = json_object()
    if data.get("pilot") is True:
        return jsonify({"error": "파일럿 요청은 /chat을 사용해 주세요."}), 400
    return _normal_chat_stream(data, cancel_on_disconnect=True)


@app.route('/chat/cancel', methods=['POST'])
def chat_cancel():
    """Cancel an in-flight non-pilot turn for the caller's browser workspace."""
    _cancel_active_turn(session["user_id"])
    return jsonify({"ok": True})

def _from_legal_backend(lookup, asked, missing):
    """Answer a page's read of the legal corpus: `lookup(url, asked, workspace=...)` as JSON, or the error to show."""
    legal_rag_url = os.getenv("LEGAL_RAG_URL", "").strip()
    asked = (asked or '').strip()
    if not asked:
        return jsonify({"error": "Nothing was asked for."}), 400
    if not legal_rag_url:
        return jsonify({"error": LEGAL_BACKEND_UNSET}), 503
    try:
        found = lookup(legal_rag_url, asked, workspace=session["user_id"])
    except legal_backend.LegalBackendUnavailable as error:
        app.logger.error("Legal corpus lookup failed (%s)", error)
        return jsonify({"error": "법률 답변 서비스에 연결할 수 없습니다."}), 502
    if found is None:
        return jsonify({"error": missing}), 404
    return jsonify(found)


@app.route('/legal_source', methods=['GET'])
def legal_source():
    """The whole document behind a source card, with the place the answer cited."""
    return _from_legal_backend(legal_backend.document, request.args.get('chunk_id'), "이 근거의 전문을 찾을 수 없습니다.")


@app.route('/law', methods=['GET'])
def law():
    """One law's articles, each with its heading and text, for showing the article a filter names."""
    return _from_legal_backend(legal_backend.law, request.args.get('name'), "이 법령을 찾을 수 없습니다.")


@app.route('/case_search', methods=['POST'])
def case_search():
    """Cases closest to what the user described, each with the statute articles it cites."""
    query = require_text(json_object().get('query'), limit=2000, allow_empty=True)
    return _from_legal_backend(lambda url, asked, workspace: {"results": legal_backend.search_cases(url, asked, workspace=workspace)},
                               query, "")


@app.route('/get_initial_state', methods=['GET'])
def get_initial_state():
    return jsonify({**_chat_state(), "csrf_token": csrf_token()})


@app.route('/conversations/new', methods=['POST'])
def new_conversation():
    """Open an empty consultation; the earlier ones stay in the list."""
    # An open consultation that is still empty is kept.
    if _conversation() in [conversation["id"] for conversation in get_conversations_from_db(session["user_id"])]:
        _open_new_conversation()
    return jsonify(_chat_state())


# A browser keeps this many attached cases in its cookie; each is about 300 bytes.
PINNED_CASES_KEPT = 8


@app.route('/conversations/case', methods=['POST'])
def attach_case():
    """Attach a case to the open consultation, or detach it with no chunk_id.

    The service then puts that passage of the case first in the evidence of every turn of the
    consultation; without it, a question that names a case is answered from whatever a search finds.
    """
    data = json_object()
    chunk_id, title = data.get("chunk_id"), data.get("title")
    # Entries of earlier server starts point at consultations that no longer exist.
    cases = {key: value for key, value in dict(session.get("cases") or []).items() if key.startswith(SERVER_START + "-")}
    cases.pop(_case_key(), None)
    if isinstance(chunk_id, str) and chunk_id.strip():
        cases[_case_key()] = {"chunk_id": chunk_id.strip()[:512], "title": str(title or "").strip()[:200]}
    # A list of pairs, oldest first: the session cookie sorts a dict's keys, and "-10" sorts before "-2".
    session["cases"] = list(cases.items())[-PINNED_CASES_KEPT:]
    return jsonify(_chat_state())


@app.route('/conversations/delete', methods=['POST'])
@conversation_work
def delete_conversation():
    """Delete the open consultation with its messages, sources and attached case, and open an empty one.

    legal_rag's turns of the consultation go first; if they cannot be deleted, nothing is.
    """
    user_id, conversation = session["user_id"], _conversation()
    legal_rag_url = os.getenv("LEGAL_RAG_URL", "").strip()
    if legal_rag_url:  # without the service no turn of this consultation was sent anywhere
        try:
            legal_backend.forget(legal_rag_url, user_id, _legal_conversation_id())
        except legal_backend.LegalBackendUnavailable as error:
            logging.error("Consultation deletion failed (%s)", error)
            return jsonify({"error": CONSULTATION_NOT_DELETED}), 502
    chat_store.delete_conversation_rows(get_db(), user_id, conversation)
    session["cases"] = [(key, value) for key, value in dict(session.get("cases") or []).items() if key != _case_key()]
    _open_new_conversation()
    return jsonify(_chat_state())


@app.route('/conversations/select', methods=['POST'])
def select_conversation():
    """Reopen one of this browser's consultations."""
    chosen = json_object().get("id")
    if chosen not in [conversation["id"] for conversation in get_conversations_from_db(session["user_id"])]:
        return jsonify({"error": "No such consultation."}), 404
    session["conversation_epoch"] = chosen
    return jsonify(_chat_state())


@app.route('/clear_chat_history_endpoint', methods=['POST']) # Added specific endpoint name
@conversation_work
def clear_chat_history_endpoint():
    try:
        user_id = session["user_id"]
        backend_url = os.getenv("LEGAL_RAG_URL", "").strip()
        if not backend_url:
            raise legal_backend.LegalBackendUnavailable("backend_not_configured")
        legal_backend.forget(backend_url, user_id)
        _open_new_conversation()
        clear_chat_history_in_db(user_id)
        return jsonify({"message": "Chat history cleared successfully."}), 200
    except Exception as e:
        logging.error("History deletion failed (%s)", type(e).__name__)
        return jsonify({"error": "Failed to clear chat history."}), 500

@app.route('/knowledge_base/status', methods=['GET'])
@limited_work
def knowledge_base_status_route():
    return jsonify(get_knowledge_base_status(session["user_id"]))

@app.route('/knowledge_base/clear', methods=['POST'])
@limited_work
def clear_knowledge_base_route():
    result = clear_knowledge_base(session["user_id"])
    return jsonify(result), 200 if result.get("ok") else 500

@app.route('/knowledge_base/search', methods=['POST'])
@limited_work
def search_knowledge_base_route():
    data = json_object()
    query = require_text(data.get("query"), limit=2000)
    if not query:
        return jsonify({"ok": False, "results": [], "error": "No query provided"}), 400
    try:
        k = max(1, min(int(data.get('k', 6)), 20))
    except (TypeError, ValueError):
        k = 6
    result = search_knowledge_base(session["user_id"], query, k=k)
    return jsonify(result), 200 if result.get("ok") else 500

@app.route('/knowledge_base/source', methods=['DELETE'])
@limited_work
def delete_knowledge_base_source_route():
    data = json_object()
    source = require_text(data.get("source"), limit=200)
    if not source:
        return jsonify({"ok": False, "message": "No source provided"}), 400
    result = delete_knowledge_base_source(session["user_id"], source)
    return jsonify(result), 200 if result.get("ok") else 500


#################################################
# --- File Upload Configuration (for OCR) --- #
#################################################
UPLOAD_FOLDER = os.path.join(REPO_ROOT, 'uploads')
ALLOWED_EXTENSIONS_OCR = {'png', 'jpg', 'jpeg', 'txt', 'pdf', 'docx'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename, allowed_extensions):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions


@app.route('/process_document_ocr', methods=['POST'])
@upload_work
def process_document_ocr():
    if llm_ocr is None:
        return jsonify({"error": "OCR processing requires optional OCR dependencies such as pytesseract."}), 503
    analysis_mode = request.form.get('analysis_mode', 'report')
    index_only = analysis_mode == 'index_only'
    llm = None if index_only else get_chat_model()
    if not index_only and llm is None:
        return jsonify({"error": "Document analysis requires an LLM provider to be configured."}), 503

    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    add_to_knowledge_base = index_only or request.form.get('add_to_knowledge_base', '').lower() in {'1', 'true', 'yes', 'on'}

    require_text(file.filename, limit=200)
    user_instructions = require_text(request.form.get("user_instructions", ""), limit=2000, allow_empty=True)
    question = require_text(request.form.get("question", ""), limit=2000, allow_empty=True)
    if not index_only and analysis_mode not in llm_ocr.DOCUMENT_ANALYSIS_MODES:
        abort(400, description="invalid_input")
    if tracing_status()["enabled"]:
        return jsonify({"error": "document_tracing_disabled"}), 403

    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    if not allowed_file(file.filename, ALLOWED_EXTENSIONS_OCR):
        return jsonify({"error": "File type not allowed for OCR"}), 400

    # The name is only a label and the temp file gets a random one, so it needs no sanitising
    # beyond dropping any path. secure_filename would drop Hangul and leave "txt".
    filename = os.path.basename(file.filename.replace("\\", "/"))
    extension = filename.rsplit('.', 1)[1].lower()
    try:
        validate_upload(file, extension)
    except DocumentRejected:
        return jsonify({"error": "document_rejected"}), 422
    temp_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, dir=app.config['UPLOAD_FOLDER'],
                                         suffix="." + extension) as temp_file:
            temp_file_path = temp_file.name
            file.save(temp_file)

        if index_only:
            extraction, status_code = llm_ocr.extract_text_from_document(temp_file_path, extension, app.logger)
            if status_code != 200:
                return jsonify(extraction), status_code
            extracted_text = extraction.get("text", "")
            if not extracted_text.strip():
                return jsonify({"error": "Could not extract text from the document, or the document is empty/non-textual."}), 400
            kb_result = ingest_text_to_vector_store(
                text=extracted_text,
                source_name=filename,
                metadata={"analysis_mode": "index_only", "uploaded_via": "document_workspace"},
                user_id=session["user_id"],
            )
            return jsonify({
                "analysis_mode": "index_only",
                "extracted_text_length": len(extracted_text),
                "knowledge_base": kb_result,
            }), 200

        result_dict, status_code = llm_ocr.analyze_document(
            file_path=temp_file_path,
            file_extension=extension,
            user_instructions=user_instructions,
            llm=llm,
            prompt_template=main_chat_prompt_template,
            logger=app.logger,
            analysis_mode=analysis_mode,
            question=question,
            include_extracted_text=add_to_knowledge_base,
            quota_reserver=reserve_ai_request,
        )
        if status_code == 429 and result_dict.get("error") == "daily_ai_quota_exceeded":
            return quota_exceeded_response(result_dict["quota_result"])
        if status_code == 200 and add_to_knowledge_base:
            result_dict["knowledge_base"] = ingest_text_to_vector_store(
                text=result_dict.pop("extracted_text", ""),
                source_name=filename,
                metadata={"analysis_mode": analysis_mode, "uploaded_via": "document_workspace"},
                user_id=session["user_id"],
            )
        return jsonify(result_dict), status_code
    except Exception as e:
        app.logger.error("Document processing failed (%s)", type(e).__name__)
        return jsonify({"error": "document_processing_failed"}), 500
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as e_clean:
                app.logger.error(f"Error cleaning up temp file {temp_file_path}: {e_clean}")


if __name__ == '__main__':
    init_db() # Initialize the database
    clear_all_chat_history()  # consultations last until the server restarts
    # Loopback only and without the debugger: Werkzeug's debugger runs code sent to it.
    app.run(host="127.0.0.1", port=5005, debug=False, use_reloader=False)
