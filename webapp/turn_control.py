"""Concurrency slots, disconnect watching, and workspace turn cancellation."""

from functools import wraps
import os
import select
import socket
from threading import BoundedSemaphore, Lock, Thread

from flask import abort, g, make_response

work_slots = BoundedSemaphore(2)
conversation_slots = BoundedSemaphore(1)
upload_slots = BoundedSemaphore(1)

_cancelling_lock = Lock()
active_turns: dict[str, set] = {}
_cancelling_turns: set = set()


def register_turn(user_id, token):
    """Track an active cancellable turn token for `user_id`."""
    with _cancelling_lock:
        active_turns.setdefault(user_id, set()).add(token)


def unregister_turn(user_id, token):
    """Remove a finished or cancelled turn token for `user_id`."""
    with _cancelling_lock:
        bucket = active_turns.get(user_id)
        if bucket is not None:
            bucket.discard(token)
            if not bucket:
                active_turns.pop(user_id, None)
        _cancelling_turns.discard(token)


def has_cancelling():
    """Return True while any turn cancellation is still unwinding."""
    with _cancelling_lock:
        return bool(_cancelling_turns)


def cancel_active_turn(user_id, *, legal_backend_mod):
    """Signal local streams and the remote backend to cancel `user_id`'s active turn."""
    with _cancelling_lock:
        turns = list(active_turns.get(user_id, ()))
        for token in turns:
            _cancelling_turns.add(token)
    legal_rag_url = os.getenv("LEGAL_RAG_URL", "").strip()
    remote = legal_backend_mod.cancel_remote(legal_rag_url, user_id) if legal_rag_url else False
    local = legal_backend_mod.cancel_workspace(user_id)
    return bool(turns) or local or remote


def watch_client_disconnect(environ, user_id, done, *, on_disconnect):
    """Poll the request socket and fire `on_disconnect` when the client closes early."""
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
                        on_disconnect(user_id)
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
                        on_disconnect(user_id)
                    return
        except Exception:
            pass

    Thread(target=watch, daemon=True).start()


def releasing_stream(iterable, release_fn):
    """Wrap a streamed response iterable so slots are released when exhausted or closed."""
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


def limited_work(function, slots=work_slots, *, grace_check=None):
    """Guard a Flask route with a non-blocking (or grace-timed) semaphore slot."""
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
                unregister_turn(*target)

        try:
            response = make_response(function(*args, **kwargs))
            turn_info = getattr(g, "_cancellable_turn", None)
        except BaseException:
            release_once(getattr(g, "_cancellable_turn", None))
            raise
        if response.is_streamed:
            response.response = releasing_stream(response.response, release_once)
            response.call_on_close(release_once)
        else:
            release_once(turn_info)
        return response

    return guarded
