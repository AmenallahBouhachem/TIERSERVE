"""Ask an OpenAI-compatible server one question, streaming, and time it from outside."""

import json
import time
from dataclasses import dataclass

import httpx

from tierserve.engines.base import EngineError


@dataclass(frozen=True)
class Answer:
    text: str
    reasoning: str
    ttft: float  # seconds until the first token arrived
    total: float
    finish_reason: str
    timings: dict  # the engine's own figures


def chat(url: str, messages: list[dict], max_tokens: int = 128, timeout: float = 600, **options) -> Answer:
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True, "cache_prompt": False, **options}
    text, reasoning, finish, timings, first, done = [], [], None, {}, None, False
    client = httpx.Client(verify=False, trust_env=False)  # made before the clock starts
    started = time.perf_counter()
    try:
        with client, client.stream("POST", url + "/v1/chat/completions", json=body, timeout=timeout) as response:
            if response.status_code != 200:
                raise EngineError(f"HTTP {response.status_code}: {response.read().decode(errors='replace')[:500]}")
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    done = True
                    break
                event = json.loads(line[6:])
                if "error" in event:
                    raise EngineError(str(event["error"]))
                timings = event.get("timings") or timings
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    finish = choice.get("finish_reason") or finish
                    if delta.get("content") or delta.get("reasoning_content"):
                        first = first or time.perf_counter()
                        text.append(delta.get("content") or "")
                        reasoning.append(delta.get("reasoning_content") or "")
    except httpx.HTTPError as e:
        raise EngineError(f"the connection to the engine broke: {type(e).__name__} {e}") from e
    ended = time.perf_counter()
    if not done or first is None:
        raise EngineError("the engine stopped in the middle of an answer" if not done else "the engine sent an empty answer")
    return Answer("".join(text), "".join(reasoning), first - started, ended - started, finish or "", timings)
