"""Run a suite of configurations and write one JSON file per configuration.

Finished configurations are skipped, so an interrupted suite continues where it stopped.
"""

import hashlib
import json
import os
import re
import socket
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

from tierserve.bench.workloads import SANITY_ANSWER, SANITY_PROMPT, make_prompt
from tierserve.client import chat
from tierserve.costmodel import place_experts
from tierserve.engines.base import ENGINE_RAM, EngineError, EngineProcess, ensure_free_ram, free_ram
from tierserve.engines.llamacpp import LlamaConfig, cpu_layers
from tierserve.gguf_meta import Model, read_model
from tierserve.hardware import gpu, profile

WORKLOAD = {"kinds": ["chat", "code", "maths"], "prompt_tokens": 1000, "output_tokens": 128, "repetitions": 5}


@dataclass(frozen=True)
class Run:
    name: str
    config: LlamaConfig
    workload: dict
    holdout: bool = False  # kept out of the fit, to test the predictions
    trace: bool = False  # record which experts are used; this slows the engine down


@dataclass(frozen=True)
class Suite:
    model: Model
    runs: list[Run]


def load_suite(path) -> Suite:
    """Read a TOML suite: [model], [base] and [workload] shared by all, then one [[run]] per configuration."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    files = {key: os.path.expandvars(value) for key, value in data["model"].items()}
    model = read_model(files["path"])
    runs = []
    for entry in data["run"]:
        settings = {**data.get("base", {}), **entry}
        name, holdout, trace = settings.pop("name"), settings.pop("holdout", False), settings.pop("trace", False)
        workload = {**WORKLOAD, **data.get("workload", {}), **settings.pop("workload", {})}
        runs.append(Run(name, _config(model, files, settings), workload, holdout, trace))
    names = [run.name for run in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: every run needs its own name")
    return Suite(model, runs)


def _config(model, files, settings) -> LlamaConfig:
    if settings.get("cpu_layers") == "all":
        settings["cpu_layers"] = list(model.expert_layer_bytes)
    if "vram_for_experts_gib" in settings:
        budget = int(settings.pop("vram_for_experts_gib") * 2**30)
        placement = place_experts(model, budget, settings.pop("policy", "loop-first"))
        settings["cpu_layers"] = cpu_layers(placement.experts, model.n_expert)
    if settings.pop("draft", False):
        settings["draft"] = files["draft"]
    unknown = settings.keys() - {f.name for f in fields(LlamaConfig)}
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
    settings = {key: tuple(value) if isinstance(value, list) else value for key, value in settings.items()}
    return LlamaConfig(model=files["path"], **settings)


def run_suite(suite: Suite, engine, out_dir, log_dir, retry_failed=False, say=lambda text: None) -> None:
    out_dir, log_dir = Path(out_dir), Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for run in suite.runs:
        path = out_dir / f"{_file_name(run, engine)}.json"
        status = json.loads(path.read_text(encoding="utf-8"))["status"] if path.exists() else None
        if status == "ok" or (status == "failed" and not retry_failed):
            say(f"{run.name}: already done ({status})")
        else:
            todo.append((run, path))
    if not todo:
        return
    _stay_awake()
    shared = {"engine": engine.name, "engine_version": engine.version, "hardware": profile(), "model_sha256": _sha256(suite.model.source, log_dir)}
    for run, path in todo:
        cool_down()
        say(f"{run.name}: running")
        result = {"name": run.name, **shared, **_measure(suite.model, run, engine, log_dir / f"{path.stem}.log")}
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(result, indent=1), encoding="utf-8")
        partial.replace(path)
        say(f"{run.name}: {result['status']} {result.get('error', '')}")


def _measure(model: Model, run: Run, engine, log_path) -> dict:
    port = _free_port()
    result = {
        "status": "failed",
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout": run.holdout,
        "config": asdict(run.config),
        "workload": run.workload,
        "command": engine.command(run.config, port),
        "requests": [],
    }
    env = dict(engine.env)
    if run.trace:
        result["trace_file"] = env["LLAMA_MOE_CACHE_TRACE"] = str(Path(log_path).with_suffix(".trace"))
    try:
        ensure_free_ram(ram_needed(model, run.config))
        with EngineProcess(result["command"], port, log_path, env) as process:
            result["load_seconds"] = process.load_seconds
            answer = _ask(process, SANITY_PROMPT, 200)
            if SANITY_ANSWER not in answer.text:
                raise EngineError(f"wrong answer to the sanity check: {answer.text[:80]!r}")
            work = run.workload
            _ask(process, make_prompt(work["kinds"][0], work["prompt_tokens"], seed=0), work["output_tokens"])  # warm-up
            disk_before = process.usage()["disk_read"]
            for repetition in range(1, work["repetitions"] + 1):
                for kind in work["kinds"]:
                    cool_down(82, 60)
                    answer = _ask(process, make_prompt(kind, work["prompt_tokens"], seed=repetition), work["output_tokens"])
                    result["requests"].append(_request(kind, repetition, answer))
            usage, card = process.usage(), gpu()
            result["disk_read_bytes"] = usage["disk_read"] - disk_before
            result["memory"] = {
                "process_rss_bytes": usage["rss"],
                "process_private_bytes": usage["private"],
                "free_ram_bytes": free_ram(),
                "gpu_used_mib": card["vram_mib"] - card["free_mib"] if card else None,
            }
        result["status"] = "ok"
    except EngineError as e:
        result["error"] = str(e)
    if Path(log_path).exists():
        result["engine_log"] = engine.parse_log(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    return result


def ram_needed(model: Model, config: LlamaConfig) -> int:
    layers = model.expert_layer_bytes
    return sum(layers[i] for i in config.cpu_layers) + model.group_bytes.get("embedding", 0) + ENGINE_RAM


def _ask(process, prompt, max_tokens):
    return chat(process.url, [{"role": "user", "content": prompt}], max_tokens=max_tokens, reasoning_effort="none")


def _request(kind, repetition, answer) -> dict:
    t, card = answer.timings, gpu() or {}
    return {
        "kind": kind,
        "repetition": repetition,
        "prompt_tokens": t.get("prompt_n"),
        "output_tokens": t.get("predicted_n"),
        "ttft_seconds": answer.ttft,
        "total_seconds": answer.total,
        "prompt_tps": t.get("prompt_per_second"),
        "decode_tps": t.get("predicted_per_second"),
        "drafted": t.get("draft_n"),
        "accepted": t.get("draft_n_accepted"),
        "gpu_temperature_c": card.get("temperature_c"),
        "gpu_clock_mhz": card.get("clock_mhz"),
    }


def cool_down(target_c=60, patience=180) -> None:
    """Let a hot laptop GPU recover, so that one run does not slow down the next."""
    deadline = time.monotonic() + patience
    while time.monotonic() < deadline and ((gpu() or {}).get("temperature_c") or 0) > target_c:
        time.sleep(3)


def _stay_awake() -> None:
    """Keep Windows from going to sleep until this program ends."""
    if sys.platform == "win32":
        import ctypes

        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)


def _file_name(run: Run, engine) -> str:
    identity = json.dumps([engine.name, engine.version, asdict(run.config), run.workload] + ["trace"] * run.trace, sort_keys=True)
    slug = re.sub(r"[^a-z0-9]+", "-", run.name.lower()).strip("-")
    return f"{slug}-{hashlib.sha256(identity.encode()).hexdigest()[:10]}"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sha256(path, cache_dir) -> str:
    """Hashing gigabytes is slow, so the result is remembered until the file changes."""
    info = os.stat(path)
    key = f"{path}|{info.st_size}|{info.st_mtime_ns}"
    cache = Path(cache_dir) / "sha256.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    if key not in known:
        with open(path, "rb") as f:
            known[key] = hashlib.file_digest(f, "sha256").hexdigest()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known, indent=1))
    return known[key]
