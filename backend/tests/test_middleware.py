"""Tests for the ASGI middleware. They run real ASGI messages through the middleware
(no HTTP server, no FastAPI needed), so they work in any environment that has Starlette."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable

import pytest

pytest.importorskip("starlette")

from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402

from app.middleware import (  # noqa: E402
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    configure_middleware,
)

# ----------------------------------------------------------------------- test helpers


class Result:
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.error: BaseException | None = None

    @property
    def starts(self) -> list[dict]:
        return [m for m in self.messages if m["type"] == "http.response.start"]

    @property
    def status(self) -> int:
        assert len(self.starts) == 1, f"expected exactly one response, got {len(self.starts)}"
        return self.starts[0]["status"]

    @property
    def headers(self) -> dict[str, str]:
        return {k.decode().lower(): v.decode() for k, v in self.starts[0]["headers"]}

    @property
    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.messages if m["type"] == "http.response.body")

    def json(self):
        return json.loads(self.body)


def call(
    app,
    *,
    method: str = "POST",
    path: str = "/predict",
    chunks: Iterable[bytes] = (b"{}",),
    headers: Iterable[tuple[str, str]] = (),
    content_length: bool = True,
    client: tuple[str, int] | None = ("203.0.113.5", 5000),
) -> Result:
    """Send one HTTP request through an ASGI app and collect everything it answers."""
    chunks = list(chunks)
    hdrs = [(k.lower().encode(), v.encode()) for k, v in headers]
    if content_length and chunks and not any(k == b"content-length" for k, _ in hdrs):
        hdrs.append((b"content-length", str(sum(len(c) for c in chunks)).encode()))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
        "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
        "scheme": "http", "headers": hdrs, "client": client, "server": ("test", 80),
    }
    queue: list[dict] = [
        {"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
        for i, chunk in enumerate(chunks)
    ] or [{"type": "http.request", "body": b"", "more_body": False}]
    result = Result()

    async def receive():
        if queue:
            return queue.pop(0)
        await asyncio.sleep(0)
        return {"type": "http.disconnect"}

    async def send(message):
        result.messages.append(message)

    async def run():
        try:
            await app(scope, receive, send)
        except BaseException as error:  # noqa: BLE001 - report it to the test instead
            result.error = error

    asyncio.run(run())
    return result


class Recorder:
    """A tiny inner app that reads the whole body and answers 200."""

    def __init__(self) -> None:
        self.calls = 0
        self.disconnected = False
        self.bytes_read = 0

    async def __call__(self, scope, receive, send):
        self.calls += 1
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                self.disconnected = True
                return
            self.bytes_read += len(message.get("body", b""))
            if not message.get("more_body"):
                break
        payload = json.dumps({"ok": True}).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": payload})


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# ---------------------------------------------------------------- BodySizeLimitMiddleware


def test_small_body_passes_through():
    inner = Recorder()
    result = call(BodySizeLimitMiddleware(inner, max_bytes=100), chunks=[b"x" * 50])
    assert result.status == 200 and inner.calls == 1


def test_body_exactly_at_the_limit_is_allowed():
    inner = Recorder()
    result = call(BodySizeLimitMiddleware(inner, max_bytes=100), chunks=[b"x" * 100])
    assert result.status == 200


def test_declared_content_length_over_limit_is_rejected_without_calling_the_app():
    inner = Recorder()
    result = call(BodySizeLimitMiddleware(inner, max_bytes=100), chunks=[b"x" * 101])
    assert result.status == 413
    assert result.json() == {"detail": "Request body too large."}
    assert result.headers["content-type"] == "application/json"
    assert inner.calls == 0


def test_lying_content_length_is_not_trusted():
    # Declares 10 bytes but actually sends 500: the running count catches it.
    inner = Recorder()
    result = call(
        BodySizeLimitMiddleware(inner, max_bytes=100),
        chunks=[b"x" * 500],
        headers=[("content-length", "10")],
    )
    assert result.status == 413
    assert result.error is None


def test_chunked_upload_without_length_is_stopped_midway():
    inner = Recorder()
    result = call(
        BodySizeLimitMiddleware(inner, max_bytes=100),
        chunks=[b"x" * 60, b"x" * 60, b"x" * 60],
        content_length=False,
    )
    assert result.status == 413  # exactly one response, even though the app also tried to react
    assert inner.disconnected is True
    assert result.error is None


def test_chunked_upload_within_the_limit_passes():
    inner = Recorder()
    result = call(
        BodySizeLimitMiddleware(inner, max_bytes=100),
        chunks=[b"x" * 40, b"x" * 40],
        content_length=False,
    )
    assert result.status == 200 and inner.bytes_read == 80


def test_invalid_content_length_is_a_400():
    inner = Recorder()
    result = call(
        BodySizeLimitMiddleware(inner, max_bytes=100),
        headers=[("content-length", "abc")],
    )
    assert result.status == 400 and inner.calls == 0


def test_app_errors_after_a_413_are_not_reported_as_server_errors():
    class Raises:
        async def __call__(self, scope, receive, send):
            await receive()  # triggers the 413 path
            raise RuntimeError("client disconnected")

    result = call(
        BodySizeLimitMiddleware(Raises(), max_bytes=10), chunks=[b"x" * 50], content_length=False
    )
    assert result.status == 413 and result.error is None


def test_errors_unrelated_to_the_limit_still_propagate():
    class Boom:
        async def __call__(self, scope, receive, send):
            raise RuntimeError("real bug")

    result = call(BodySizeLimitMiddleware(Boom(), max_bytes=100))
    assert isinstance(result.error, RuntimeError)


def test_non_http_scopes_are_passed_through():
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    asyncio.run(BodySizeLimitMiddleware(inner, 10)({"type": "lifespan"}, None, None))
    assert seen == ["lifespan"]


# -------------------------------------------------------------------- RateLimitMiddleware


def make_limiter(limit=3, window=60.0, **kwargs):
    clock = FakeClock()
    inner = Recorder()
    return RateLimitMiddleware(inner, limit=limit, window=window, clock=clock, **kwargs), inner, clock


def test_requests_up_to_the_limit_pass_then_429():
    limiter, inner, _ = make_limiter(limit=3)
    assert [call(limiter).status for _ in range(3)] == [200, 200, 200]
    blocked = call(limiter)
    assert blocked.status == 429
    assert blocked.json() == {"detail": "Too many requests. Please wait a moment and try again."}
    assert inner.calls == 3  # the blocked request never reached the app


def test_retry_after_header_counts_down_with_the_window():
    limiter, _, clock = make_limiter(limit=1, window=60)
    assert call(limiter).status == 200  # at t=1000
    clock.now += 10
    blocked = call(limiter)
    assert blocked.status == 429 and blocked.headers["retry-after"] == "50"
    clock.now += 49.5
    assert call(limiter).headers["retry-after"] == "1"  # rounded up, never 0


def test_window_slides_so_old_requests_stop_counting():
    limiter, _, clock = make_limiter(limit=2, window=60)
    assert call(limiter).status == 200  # t=0
    clock.now += 30
    assert call(limiter).status == 200  # t=30
    assert call(limiter).status == 429
    clock.now += 31  # t=61: the first request has left the window, the second has not
    assert call(limiter).status == 200
    assert call(limiter).status == 429


def test_clients_are_limited_independently():
    limiter, _, _ = make_limiter(limit=1)
    assert call(limiter, client=("198.51.100.1", 1)).status == 200
    assert call(limiter, client=("198.51.100.1", 2)).status == 429  # same IP, new port
    assert call(limiter, client=("198.51.100.2", 1)).status == 200


def test_requests_without_client_info_share_one_bucket():
    limiter, _, _ = make_limiter(limit=1)
    assert call(limiter, client=None).status == 200
    assert call(limiter, client=None).status == 429


@pytest.mark.parametrize(
    ("method", "path"),
    [("OPTIONS", "/predict"), ("GET", "/health"), ("GET", "/docs"), ("POST", "/other"), ("GET", "/predict")],
)
def test_only_post_predict_is_counted(method, path):
    limiter, _, _ = make_limiter(limit=1)
    assert call(limiter).status == 200  # uses up the single allowed prediction
    assert call(limiter, method=method, path=path).status == 200  # never limited


def test_memory_is_bounded_by_evicting_the_least_recently_seen_client():
    limiter, _, _ = make_limiter(limit=1, max_clients=2)
    for last_octet in (1, 2, 3):
        assert call(limiter, client=(f"192.0.2.{last_octet}", 1)).status == 200
    assert len(limiter._hits) == 2
    # .1 was evicted, so it is treated as a new client again; .3 is still tracked and limited
    assert call(limiter, client=("192.0.2.3", 1)).status == 429
    assert call(limiter, client=("192.0.2.1", 1)).status == 200


def test_non_http_scopes_are_not_limited():
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    limiter = RateLimitMiddleware(inner, limit=1, clock=FakeClock())
    for _ in range(3):  # lifespan/websocket scopes must never be counted or blocked
        asyncio.run(limiter({"type": "lifespan"}, None, None))
    assert seen == ["lifespan"] * 3


# ------------------------------------------- configure_middleware (composed with CORS)

ORIGIN = "http://localhost:5173"


async def predict_endpoint(request: Request):
    body = await request.json()
    return JSONResponse({"echo": body})


def make_app(**overrides):
    app = Starlette(routes=[Route("/predict", predict_endpoint, methods=["POST"])])
    options = dict(
        cors_origins=[ORIGIN], cors_origin_regex=None, max_body_bytes=200, rate_limit_per_minute=2
    )
    options.update(overrides)
    configure_middleware(app, **options)
    return app


def post(app, origin=ORIGIN, **kwargs):
    kwargs.setdefault("chunks", [b'{"a": 1}'])
    kwargs.setdefault("headers", [("origin", origin), ("content-type", "application/json")])
    return call(app, **kwargs)


def test_normal_request_works_end_to_end_with_cors_header():
    result = post(make_app())
    assert result.status == 200 and result.json() == {"echo": {"a": 1}}
    assert result.headers["access-control-allow-origin"] == ORIGIN


def test_429_responses_carry_cors_headers_so_the_browser_can_read_them():
    app = make_app()
    post(app), post(app)
    blocked = post(app)
    assert blocked.status == 429
    assert blocked.headers["access-control-allow-origin"] == ORIGIN


def test_413_responses_carry_cors_headers_too():
    result = post(make_app(), chunks=[b"x" * 500])
    assert result.status == 413
    assert result.headers["access-control-allow-origin"] == ORIGIN


def test_unknown_origins_get_no_cors_header_even_on_errors():
    app = make_app()
    post(app, origin="https://evil.example"), post(app, origin="https://evil.example")
    blocked = post(app, origin="https://evil.example")
    assert blocked.status == 429 and "access-control-allow-origin" not in blocked.headers


def test_preflight_requests_are_answered_by_cors_and_never_rate_limited():
    app = make_app(rate_limit_per_minute=1)
    post(app)
    for _ in range(5):
        preflight = call(
            app, method="OPTIONS", chunks=[],
            headers=[("origin", ORIGIN), ("access-control-request-method", "POST"),
                     ("access-control-request-headers", "content-type")],
        )
        assert preflight.status == 200
        assert preflight.headers["access-control-allow-origin"] == ORIGIN


def test_limits_can_be_disabled_with_zero():
    app = make_app(rate_limit_per_minute=0, max_body_bytes=0)
    assert [post(app).status for _ in range(10)] == [200] * 10
    assert post(app, chunks=[b'{"pad": "' + b"x" * 5000 + b'"}']).status == 200
