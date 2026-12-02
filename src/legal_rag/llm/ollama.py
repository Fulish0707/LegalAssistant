"""Chat completions through Ollama's ``/api/chat`` with JSON-schema constrained output."""

from __future__ import annotations

import json
import logging
import re
import socket
import time

import httpx
from pydantic import BaseModel, ValidationError

from .base import ModelResponse, StructuredOutputError
from .cancel import TurnCancelled, active_cancel, check_cancelled

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
logger = logging.getLogger(__name__)


def _shutdown_connection_socket(conn) -> None:
    cur = conn
    for _ in range(6):
        if isinstance(cur, socket.socket):
            try:
                cur.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return
        nxt = None
        for attr in ("_sock", "_network_stream", "_connection"):
            val = getattr(cur, attr, None)
            if val is not None and val is not cur:
                nxt = val
                break
        if nxt is None:
            return
        cur = nxt


def _abort_httpx_client(client: httpx.Client) -> None:
    """Shutdown active TCP sockets before closing the client to unblock prefill reads."""
    pool = getattr(getattr(client, "_transport", None), "_pool", None)
    for conn in list(getattr(pool, "_connections", ())):
        _shutdown_connection_socket(conn)
    try:
        client.close()
    except Exception:
        pass


class OllamaChatModel:
    def __init__(self, model: str, base_url: str, timeout: float = 120.0, transport: httpx.BaseTransport | None = None, think: bool = False, num_ctx: int | None = None) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.name = f"ollama:{model}"
        self.think = think
        self._base_url = base_url
        self._timeout = timeout
        self._transport = transport
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def _consume_stream(self, client: httpx.Client, payload: dict, on_text, token) -> dict:
        body, pieces = {}, []
        with client.stream("POST", "/api/chat", json=payload) as response:
            remove = token.add_callback(response.close) if (token is not None and hasattr(token, "add_callback")) else None
            try:
                response.raise_for_status()
                for line in response.iter_lines():
                    check_cancelled()
                    if not line:
                        continue
                    body = json.loads(line)
                    if "error" in body:
                        raise RuntimeError(f"ollama: {body['error']}")
                    piece = (body.get("message") or {}).get("content", "")
                    if piece:
                        pieces.append(piece)
                        if on_text is not None:
                            on_text(piece)
            finally:
                if remove is not None:
                    remove()
        check_cancelled()
        # The last line carries the counters the log reads; the text is all the pieces.
        body["message"] = {"content": "".join(pieces)}
        return body

    def generate(self, messages, *, response_schema: type[BaseModel] | None = None, temperature: float = 0.2, max_tokens: int = 1024,
                 on_text=None) -> ModelResponse:
        check_cancelled()
        token = active_cancel()
        use_stream = on_text is not None or token is not None
        payload: dict = {
            "model": self.model,
            "messages": [message.model_dump() for message in messages],
            "stream": use_stream,
            "think": self.think,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if response_schema is not None:
            payload["format"] = response_schema.model_json_schema()
        if self.num_ctx is not None:
            payload["options"]["num_ctx"] = self.num_ctx
        started = time.perf_counter()
        if not use_stream:
            response = self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            body = response.json()
        elif token is not None and self._transport is None:
            client = httpx.Client(base_url=self._base_url, timeout=self._timeout)
            remove = token.add_callback(lambda: _abort_httpx_client(client)) if hasattr(token, "add_callback") else None
            try:
                check_cancelled()
                body = self._consume_stream(client, payload, on_text, token=None)
            except (httpx.HTTPError, OSError, RuntimeError):
                if token.is_set():
                    raise TurnCancelled() from None
                raise
            finally:
                if remove is not None:
                    remove()
                try:
                    client.close()
                except Exception:
                    pass
        else:
            try:
                body = self._consume_stream(self._client, payload, on_text, token=token)
            except (httpx.HTTPError, OSError, RuntimeError):
                if token is not None and token.is_set():
                    raise TurnCancelled() from None
                raise
        # Counters only: legal documents, questions, and model output stay out of logs.
        logger.info(
            "ollama_generation model=%s schema=%s wall_ms=%.1f total_ms=%.1f "
            "load_ms=%.1f prompt_ms=%.1f generation_ms=%.1f "
            "prompt_tokens=%s output_tokens=%s stop=%s",
            self.model, response_schema.__name__ if response_schema else "text",
            (time.perf_counter() - started) * 1000,
            (body.get("total_duration") or 0) / 1_000_000,
            (body.get("load_duration") or 0) / 1_000_000,
            (body.get("prompt_eval_duration") or 0) / 1_000_000,
            (body.get("eval_duration") or 0) / 1_000_000,
            body.get("prompt_eval_count"), body.get("eval_count"), body.get("done_reason"),
        )
        text = (body.get("message") or {}).get("content", "")
        if response_schema is None:
            return ModelResponse(text=text, raw=body)
        cleaned = _FENCE.sub(r"\1", text)
        try:
            parsed = response_schema.model_validate_json(cleaned)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            raise StructuredOutputError(f"{response_schema.__name__}: {exc}", text) from exc
        return ModelResponse(text=text, parsed=parsed, raw=body)
