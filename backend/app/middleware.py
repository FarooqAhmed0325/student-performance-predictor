"""Request-size limit and per-client rate limit, as small pure-ASGI middleware.

They use only the standard library, so they can be unit-tested without FastAPI
(see tests/test_middleware.py). Both answer with JSON in the same ``{"detail": ...}``
shape FastAPI uses, so the frontend handles every error the same way.

ORDER MATTERS: ``configure_middleware`` adds CORS *last*, which makes it the outermost
layer. That way even a 413/429 produced here carries CORS headers; without them the browser
would hide the response and the user would see "Service temporarily unavailable" instead
of the real reason.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Iterable, MutableMapping
from typing import Any

from starlette.middleware.cors import CORSMiddleware

logger = logging.getLogger(__name__)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


async def _send_json(
    send: Send, status: int, detail: str, extra_headers: Iterable[tuple[bytes, bytes]] = ()
) -> None:
    body = json.dumps({"detail": detail}).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        *extra_headers,
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def _header(scope: Scope, name: bytes) -> bytes | None:
    for key, value in scope.get("headers", []):
        if key == name:
            return value
    return None


class BodySizeLimitMiddleware:
    """Reject request bodies larger than ``max_bytes`` with HTTP 413.

    Two checks: the declared ``Content-Length`` (cheap, rejects before reading anything) and
    a running byte count for requests that send no length (chunked uploads).
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _header(scope, b"content-length")
        if declared is not None:
            try:
                declared_size = int(declared)
            except ValueError:
                await _send_json(send, 400, "Invalid Content-Length header.")
                return
            if declared_size > self.max_bytes:
                await _send_json(send, 413, "Request body too large.")
                return

        received = 0
        answered = False  # True once WE sent the 413 (the app must then stay silent)
        app_started_response = False

        async def limited_receive() -> Message:
            nonlocal received, answered
            message = await receive()
            if message["type"] == "http.request" and not answered:
                received += len(message.get("body", b""))
                if received > self.max_bytes and not app_started_response:
                    answered = True
                    await _send_json(send, 413, "Request body too large.")
                    # Tell the app the client went away. (Raising an error here would be
                    # caught by FastAPI's body parsing and turned into a 400 instead.)
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal app_started_response
            if answered:
                return
            if message["type"] == "http.response.start":
                app_started_response = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not answered:
                raise
            # We already rejected the request with 413. The app was told the client
            # disconnected and may have raised because of that; it is not a server error.
            logger.debug("Ignoring app error after rejecting an oversized body", exc_info=True)


class RateLimitMiddleware:
    """Sliding-window limit: at most ``limit`` matching requests per client per ``window`` seconds.

    Only requests matching ``methods`` and ``paths`` are counted (by default ``POST /predict``),
    so CORS preflights, health checks and the docs are never limited.

    Honest limitations (fine for a demo, know them before relying on it):
    * State lives in this process's memory: with N worker processes the effective limit is
      N times higher, and a restart resets it. Use a shared store (e.g. Redis) or the
      hosting platform's limiter if you need exact global limits.
    * Clients are identified by IP address. Behind a reverse proxy (Render, Heroku, ...) the
      app sees the proxy's address unless uvicorn runs with ``--proxy-headers
      --forwarded-allow-ips='*'``; only enable that when the proxy is the only way in.
    * At most ``max_clients`` addresses are tracked; the least recently seen are dropped first.
    """

    def __init__(
        self,
        app: ASGIApp,
        limit: int,
        window: float = 60.0,
        paths: tuple[str, ...] = ("/predict",),
        methods: tuple[str, ...] = ("POST",),
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app = app
        self.limit = limit
        self.window = window
        self.paths = paths
        self.methods = methods
        self.max_clients = max_clients
        self.clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def _client_key(self, scope: Scope) -> str:
        client = scope.get("client")
        return str(client[0]) if client else "unknown"

    def _check(self, key: str) -> int | None:
        """Record a request. Returns None if allowed, else seconds until a slot frees up."""
        now = self.clock()
        hits = self._hits.get(key)
        if hits is None:
            hits = self._hits[key] = deque()
        else:
            self._hits.move_to_end(key)

        while hits and hits[0] <= now - self.window:
            hits.popleft()

        if len(hits) >= self.limit:
            return max(1, math.ceil(hits[0] + self.window - now))

        hits.append(now)
        while len(self._hits) > self.max_clients:
            self._hits.popitem(last=False)
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") not in self.methods
            or scope.get("path") not in self.paths
        ):
            await self.app(scope, receive, send)
            return

        # No `await` between the check and the update, so this is atomic on the event loop.
        retry_after = self._check(self._client_key(scope))
        if retry_after is not None:
            logger.warning("Rate limit hit by %s", self._client_key(scope))
            await _send_json(
                send,
                429,
                "Too many requests. Please wait a moment and try again.",
                [(b"retry-after", str(retry_after).encode())],
            )
            return
        await self.app(scope, receive, send)


def configure_middleware(
    app: Any,
    *,
    cors_origins: Iterable[str],
    cors_origin_regex: str | None,
    max_body_bytes: int,
    rate_limit_per_minute: int,
) -> None:
    """Install the middleware stack on a Starlette/FastAPI app.

    Starlette makes the LAST middleware added the OUTERMOST one, so the order below gives:
    CORS -> body-size limit -> rate limit -> application.
    """
    if rate_limit_per_minute > 0:
        app.add_middleware(RateLimitMiddleware, limit=rate_limit_per_minute, window=60.0)
    if max_body_bytes > 0:
        app.add_middleware(BodySizeLimitMiddleware, max_bytes=max_body_bytes)

    # CORS: browsers block cross-origin calls unless the API explicitly allows the
    # frontend's origin. We list origins explicitly (never "*") and send no cookies.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_origin_regex=cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
