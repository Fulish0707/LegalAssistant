"""Cooperative per-thread turn cancellation."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import threading

_STATE = threading.local()


class TurnCancelled(Exception):
    """Raised on the worker thread when a streaming client disconnects."""


class CancelToken:
    """Thread-safe cancellation flag with immediate abort callbacks."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def add_callback(self, fn: Callable[[], None]) -> Callable[[], None]:
        already_cancelled = False
        with self._lock:
            if self._event.is_set():
                already_cancelled = True
            else:
                self._callbacks.append(fn)
        if already_cancelled:
            try:
                fn()
            except Exception:
                pass
            return lambda: None

        def remove() -> None:
            with self._lock:
                try:
                    self._callbacks.remove(fn)
                except ValueError:
                    pass

        return remove

    def set(self) -> None:
        with self._lock:
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for fn in callbacks:
            try:
                fn()
            except Exception:
                pass


def active_cancel() -> CancelToken | threading.Event | None:
    return getattr(_STATE, "event", None)


def check_cancelled() -> None:
    event = active_cancel()
    if event is not None and event.is_set():
        raise TurnCancelled()


@contextmanager
def cancel_scope(event: CancelToken | threading.Event | None):
    previous = active_cancel()
    _STATE.event = event
    try:
        yield
    finally:
        _STATE.event = previous
