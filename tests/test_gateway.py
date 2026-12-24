import itertools
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import psutil
import pytest
import uvicorn

from tierserve.client import chat
from tierserve.engines.base import EngineError, EngineProcess, free_port
from tierserve.gateway import create_app
from tierserve.supervisor import Supervisor

HELLO = [{"role": "user", "content": "hello"}]
HTTP = httpx.Client(verify=False, trust_env=False)  # loading certificates for every call would take longer than the answers


def fake(tmp_path, *args):
    port = free_port()
    return EngineProcess([sys.executable, "-m", "tierserve.engines.fake", "--port", str(port), *args], port, tmp_path / "engine.log", ready_timeout=30)


@contextmanager
def gateway(make, users=1, queue=2, delays=(0.1, 0.1)):
    with Supervisor(make, delays) as engine, serving(engine, users, queue) as url:
        yield url


@contextmanager
def serving(engine, users=1, queue=2):
    """A real server on a real port: clients that leave cannot be imitated otherwise."""
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(engine, "fake", users, queue), port=port, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        wait_for(lambda: server.started)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join()


def wait_for(condition, seconds=15):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited too long"
        time.sleep(0.02)


def post(url, max_tokens, **options):
    return HTTP.post(url + "/v1/chat/completions", json={"messages": HELLO, "max_tokens": max_tokens, **options}, timeout=30)


def health(url):
    return HTTP.get(url + "/health").json()


def metric(url, name):
    lines = HTTP.get(url + "/metrics").text.splitlines()
    return next((float(line.rsplit(" ", 1)[1]) for line in lines if line.startswith(name + " ")), 0)


def outcomes(url, kind):
    return metric(url, f'tierserve_requests_total{{outcome="{kind}"}}')


def test_tokens_arrive_one_by_one(tmp_path):
    with gateway(lambda: fake(tmp_path, "--tps", "20")) as url:
        answer = chat(url, HELLO, max_tokens=10)
        assert answer.text.split() == ["tok"] * 10
        assert answer.ttft < answer.total / 2
        assert HTTP.get(url + "/v1/models").json()["data"][0]["id"] == "fake"


def test_an_answer_can_come_in_one_piece(tmp_path):
    with gateway(lambda: fake(tmp_path)) as url:
        reply = post(url, 3)
        assert reply.json()["choices"][0]["message"]["content"].split() == ["tok"] * 3


def test_the_engines_own_refusals_are_passed_on(tmp_path):
    with gateway(lambda: fake(tmp_path)) as url:
        reply = HTTP.post(url + "/v1/chat/completions", json={"max_tokens": 3})
        assert reply.status_code == 400 and "messages" in reply.json()["error"]["message"]


def test_requests_wait_their_turn_and_a_full_queue_says_so_at_once(tmp_path):
    with gateway(lambda: fake(tmp_path, "--tps", "10"), queue=1) as url, ThreadPoolExecutor(2) as pool:
        first = pool.submit(chat, url, HELLO, 15)
        wait_for(lambda: health(url)["running"] == 1)
        second = pool.submit(chat, url, HELLO, 2)
        wait_for(lambda: health(url)["waiting"] == 1)
        started = time.perf_counter()
        refused = post(url, 2)
        assert time.perf_counter() - started < 0.5
        assert refused.status_code == 429 and refused.json()["error"]["type"] == "server_busy"
        assert int(refused.headers["retry-after"]) > 0
        assert len(first.result().text.split()) == 15 and len(second.result().text.split()) == 2
        wait_for(lambda: outcomes(url, "ok") == 2)
        assert outcomes(url, "server_busy") == 1


def test_users_are_served_together(tmp_path):
    with gateway(lambda: fake(tmp_path, "--tps", "10", "--slots", "2"), users=2) as url, ThreadPoolExecutor(2) as pool:
        started = time.perf_counter()
        list(pool.map(lambda _: chat(url, HELLO, max_tokens=10), range(2)))
        assert time.perf_counter() - started < 1.7  # one after the other takes 2 s


@pytest.mark.parametrize("stream", [True, False])
def test_the_engine_stops_working_for_a_client_that_left(tmp_path, stream):
    with gateway(lambda: fake(tmp_path, "--tps", "50")) as url:
        with pytest.raises(httpx.ReadTimeout):
            with HTTP.stream("POST", url + "/v1/chat/completions", json={"messages": HELLO, "max_tokens": 1000, "stream": stream}, timeout=0.5) as reply:
                for _ in reply.iter_bytes():
                    raise httpx.ReadTimeout("enough")
        started = time.perf_counter()
        assert len(chat(url, HELLO, max_tokens=2).text.split()) == 2
        assert time.perf_counter() - started < 3  # the abandoned answer would have taken 20 s
        wait_for(lambda: outcomes(url, "ok") == 1)
        assert outcomes(url, "client_left") == 1


def test_hanging_up_at_the_end_is_a_complete_answer(tmp_path):
    with gateway(lambda: fake(tmp_path, "--linger", "0.5")) as url:
        chat(url, HELLO, max_tokens=1)  # closes the connection at [DONE]
        wait_for(lambda: outcomes(url, "ok") == 1, 2)
        assert outcomes(url, "client_left") == 0


def test_a_client_can_leave_the_queue(tmp_path):
    with gateway(lambda: fake(tmp_path, "--tps", "10")) as url, ThreadPoolExecutor(1) as pool:
        first = pool.submit(chat, url, HELLO, 15)
        wait_for(lambda: health(url)["running"] == 1)
        with pytest.raises(httpx.ReadTimeout):
            HTTP.post(url + "/v1/chat/completions", json={"messages": HELLO}, timeout=0.3)
        wait_for(lambda: health(url)["waiting"] == 0, 1)
        assert health(url)["running"] == 1
        assert len(first.result().text.split()) == 15


def test_a_crash_is_reported_and_the_engine_comes_back(tmp_path):
    with gateway(lambda: fake(tmp_path, "--crash-after", "3")) as url:
        reply = post(url, 10, stream=True)
        events = [line for line in reply.text.splitlines() if line]
        assert "tok" in events[0] and "[DONE]" not in reply.text
        assert json.loads(events[-1].removeprefix("data: "))["error"]["type"] == "engine_error"
        with pytest.raises(EngineError, match="engine_error"):  # as an ordinary client sees it
            chat(url, HELLO, max_tokens=10)
        assert len(chat(url, HELLO, max_tokens=2).text.split()) == 2  # waited for the restart
        assert metric(url, "tierserve_engine_restarts_total") == 2
        assert post(url, 10).status_code == 502
        wait_for(lambda: outcomes(url, "engine_error") == 3)


def test_a_request_waits_while_the_engine_is_dying(tmp_path):
    """For a moment the process still exists but no longer listens."""
    with fake(tmp_path) as alive:

        class Engine:
            ready, gave_up, restarts = True, False, 0
            urls = [f"http://127.0.0.1:{free_port()}"]

            @property
            def url(self):
                return self.urls.pop() if self.urls else alive.url

        with serving(Engine()) as url:
            assert post(url, 2).json()["choices"][0]["message"]["content"].split() == ["tok"] * 2


def test_gives_up_when_the_engine_cannot_come_back(tmp_path):
    starts = itertools.count()
    with gateway(lambda: fake(tmp_path, *(["--crash-after", "1"] if next(starts) == 0 else ["--fail-load"]))) as url:
        post(url, 5)
        wait_for(lambda: health(url)["status"] == "failed")
        assert HTTP.get(url + "/health").status_code == 503
        reply = post(url, 5)
        assert reply.status_code == 503 and reply.json()["error"]["type"] == "engine_down"
        assert metric(url, "tierserve_engine_up") == 0
    assert next(starts) == 3


def test_metrics_describe_the_answers(tmp_path):
    with gateway(lambda: fake(tmp_path, "--tps", "50")) as url:
        chat(url, HELLO, max_tokens=5)
        post(url, 5)
        wait_for(lambda: outcomes(url, "ok") == 2)
        assert metric(url, "tierserve_engine_up") == 1
        assert metric(url, "tierserve_output_tokens_total") == 10
        assert metric(url, "tierserve_prompt_tokens_total") == 2
        assert metric(url, "tierserve_first_token_seconds_count") == 1  # only streaming shows it
        assert metric(url, "tierserve_decode_tokens_per_second_sum") == 100
        assert metric(url, "tierserve_queue_seconds_count") == 2


def test_a_model_that_does_not_load_is_an_error_at_once(tmp_path):
    with pytest.raises(EngineError, match="out of memory"):
        Supervisor(lambda: fake(tmp_path, "--fail-load")).__enter__()


def test_stopping_during_a_restart_leaves_nothing_running(tmp_path):
    made = []

    def make():
        made.append(fake(tmp_path, *(["--load-time", "60"] if made else [])))
        return made[-1]

    with Supervisor(make, delays=(0,)) as engine:
        psutil.Process(engine.process.pid).kill()
        wait_for(lambda: len(made) == 2 and made[1].running)
        assert not engine.ready
    assert not any(process.running for process in made)
