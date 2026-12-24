"""One OpenAI-compatible endpoint in front of an engine: a limited queue, clear errors and metrics."""

import asyncio
import json
import time
from contextlib import aclosing, asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

SECONDS = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)
TOKENS_PER_SECOND = (1, 2, 5, 10, 15, 20, 25, 30, 40, 60, 100, 200)


class Refusal(Exception):
    """An error that the client receives in OpenAI's format."""

    def __init__(self, status: int, kind: str, message: str, retry_after: int):
        self.status, self.kind, self.retry_after = status, kind, retry_after
        self.body = {"error": {"message": message, "type": kind, "param": None, "code": kind}}


def _engine_stopped() -> Refusal:
    return Refusal(502, "engine_error", "the engine stopped in the middle of this answer; it is being started again", 1)


def create_app(engine, model: str, users: int = 1, queue: int = 8) -> FastAPI:
    """`engine` is a Supervisor; `users` are answered at the same time and `queue` more may wait."""

    @asynccontextmanager
    async def lifespan(_):
        # the engine is local and plain HTTP; an answer may take minutes, so only connecting has a time limit
        async with httpx.AsyncClient(verify=False, trust_env=False, timeout=httpx.Timeout(None, connect=5)) as http:
            gateway.http = http
            yield

    app = FastAPI(title="TierServe", lifespan=lifespan)
    gateway = app.state.gateway = Gateway(engine, users, queue)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return _Relay(gateway, await request.body())

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "tierserve"}]}

    @app.get("/health")
    async def health():
        status = "ok" if engine.ready else "failed" if engine.gave_up else "restarting"
        return JSONResponse({"status": status, "running": gateway.running, "waiting": gateway.waiting}, 200 if engine.ready else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(gateway.metrics.registry), media_type="text/plain; version=0.0.4")

    return app


class Gateway:
    def __init__(self, engine, users, queue):
        self.engine, self.limit = engine, users + queue
        self.http = None
        self.inside = self.running = 0
        self.metrics = Metrics(self)
        self._slots = asyncio.Semaphore(users)

    @property
    def waiting(self) -> int:
        return self.inside - self.running

    async def answer(self, body: bytes, scope, receive, send) -> str:
        """Pass one request to the engine and its answer to the client. Returns how it ended."""
        try:
            return await self._relay(body, scope, receive, send)
        except Refusal as refusal:
            await JSONResponse(refusal.body, refusal.status, {"Retry-After": str(refusal.retry_after)})(scope, receive, send)
            return refusal.kind

    @asynccontextmanager
    async def _turn(self):
        """Wait for a free place."""
        if self.inside >= self.limit:
            raise Refusal(429, "server_busy", f"{self.running} requests are being answered and {self.waiting} are waiting; try again later", 5)
        self.inside += 1
        try:
            async with self._slots:
                self.running += 1
                try:
                    yield
                finally:
                    self.running -= 1
        finally:
            self.inside -= 1

    async def _ask(self, body: bytes) -> httpx.Response:
        """Hand the request to the engine, and wait for the engine if it is being restarted."""
        request = {"content": body, "headers": {"Content-Type": "application/json"}}
        closed_since = None
        while True:
            if self.engine.ready:
                try:
                    return await self.http.send(self.http.build_request("POST", self.engine.url + "/v1/chat/completions", **request), stream=True)
                except httpx.ConnectError:
                    # it is just dying: a program that holds gigabytes needs a moment for that. It never saw this request.
                    closed_since = closed_since or time.monotonic()
                    if time.monotonic() - closed_since > 30:
                        raise
            elif self.engine.gave_up:
                raise Refusal(503, "engine_down", "the engine keeps stopping and is no longer restarted; see its log on the server", 60)
            else:
                closed_since = None
            await asyncio.sleep(0.05)

    async def _relay(self, body, scope, receive, send) -> str:
        arrived = time.perf_counter()
        async with self._turn():
            self.metrics.queue.observe(time.perf_counter() - arrived)
            answer = _Answer()
            streaming = False
            try:
                async with aclosing(await self._ask(body)) as reply:
                    streaming = reply.headers.get("content-type", "").startswith("text/event-stream")
                    if not streaming:
                        whole = await reply.aread()
                        if reply.is_success:
                            self.metrics.add(json.loads(whole).get("timings"))
                        await Response(whole, reply.status_code, media_type="application/json")(scope, receive, send)
                        return "ok" if reply.is_success else "bad_request" if reply.is_client_error else "engine_error"
                    headers = [(b"content-type", b"text/event-stream"), (b"cache-control", b"no-cache")]
                    await send({"type": "http.response.start", "status": reply.status_code, "headers": headers})
                    async for chunk in reply.aiter_bytes():
                        waited_for_first = not answer.started
                        answer.feed(chunk)
                        if waited_for_first and answer.started:
                            self.metrics.first_token.observe(time.perf_counter() - arrived)
                        await send({"type": "http.response.body", "body": chunk, "more_body": True})
                failed = not answer.done
            except httpx.TransportError:
                if not streaming:
                    raise _engine_stopped() from None
                failed = True
            except asyncio.CancelledError:
                if not answer.done:
                    raise
                failed = False  # many clients hang up at [DONE], which is a complete answer
            # the status line is gone already, so a failure can only be told as an event
            last = f"data: {json.dumps(_engine_stopped().body)}\n\n".encode() if failed and not answer.error else b""
            await send({"type": "http.response.body", "body": last, "more_body": False})
            self.metrics.add(answer.timings)
            return "engine_error" if failed or answer.error else "ok"


class _Relay(Response):
    """Ends the work as soon as the client leaves, whether it was waiting or being answered."""

    def __init__(self, gateway: Gateway, request: bytes):
        super().__init__()
        self._gateway, self._request = gateway, request

    async def __call__(self, scope, receive, send):
        work = asyncio.create_task(self._gateway.answer(self._request, scope, receive, send))
        left = asyncio.create_task(_client_left(receive))
        try:
            await asyncio.wait({work, left}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (work, left):
                task.cancel()
            await asyncio.wait({work, left})
        self._gateway.metrics.requests.labels("client_left" if work.cancelled() else work.result()).inc()


async def _client_left(receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


class _Answer:
    """What a streamed answer tells while it passes through."""

    def __init__(self):
        self.started = self.done = self.error = False
        self.timings = None
        self._rest = b""

    def feed(self, chunk: bytes) -> None:
        *lines, self._rest = (self._rest + chunk).split(b"\n")
        for line in lines:
            if line.strip() == b"data: [DONE]":
                self.done = True
            elif line.startswith(b"data: "):
                event = json.loads(line[6:])
                self.error = self.error or "error" in event
                self.timings = event.get("timings") or self.timings
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    self.started = self.started or any(delta.get(key) for key in ("content", "reasoning_content", "tool_calls"))


class Metrics:
    """For Prometheus. Speeds are the engine's own figures; times are what the client sees."""

    def __init__(self, gateway: Gateway):
        self.registry = CollectorRegistry()
        self._gateway = gateway
        self.requests = Counter("tierserve_requests", "Requests by how they ended", ["outcome"], registry=self.registry)
        self.queue = Histogram("tierserve_queue_seconds", "Time spent waiting for a free place", buckets=SECONDS, registry=self.registry)
        self.first_token = Histogram(
            "tierserve_first_token_seconds", "Time from the request to the first token, waiting included; streamed answers only", buckets=SECONDS, registry=self.registry
        )
        self._speed = Histogram("tierserve_decode_tokens_per_second", "Speed of each answer", buckets=TOKENS_PER_SECOND, registry=self.registry)
        self._prompt = Counter("tierserve_prompt_tokens", "Prompt tokens read", registry=self.registry)
        self._output = Counter("tierserve_output_tokens", "Tokens written", registry=self.registry)
        self.registry.register(self)

    def add(self, timings: dict | None) -> None:
        if timings:
            self._prompt.inc(timings.get("prompt_n", 0))
            self._output.inc(timings.get("predicted_n", 0))
            self._speed.observe(timings.get("predicted_per_second", 0))

    def collect(self):
        """Read at the moment somebody asks."""
        gateway, engine = self._gateway, self._gateway.engine
        yield GaugeMetricFamily("tierserve_requests_running", "Requests being answered", gateway.running)
        yield GaugeMetricFamily("tierserve_requests_waiting", "Requests in the queue", gateway.waiting)
        yield GaugeMetricFamily("tierserve_engine_up", "1 if the engine is ready", int(engine.ready))
        yield CounterMetricFamily("tierserve_engine_restarts", "Times the engine was started again", engine.restarts)
