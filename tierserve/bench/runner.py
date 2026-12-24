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
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

from tierserve.bench.quality import grade, make_questions, score
from tierserve.bench.workloads import SANITY_ANSWER, SANITY_PROMPT, make_prompt
from tierserve.client import chat
from tierserve.costmodel import place_experts
from tierserve.engines.base import ENGINE_RAM, RAM_MARGIN, EngineError, EngineProcess, ensure_free_ram, free_ram
from tierserve.engines.llamacpp import LlamaConfig, cpu_layers
from tierserve.engines.strata import StrataConfig
from tierserve.gguf_meta import Model, read_model
from tierserve.hardware import gpu, hold_ram, profile

WORKLOAD = {"kinds": ["chat", "code", "maths"], "prompt_tokens": 1000, "output_tokens": 128, "repetitions": 5, "users": 1}


@dataclass(frozen=True)
class Run:
    name: str
    config: LlamaConfig
    workload: dict
    holdout: bool = False  # kept out of the fit, to test the predictions
    trace: bool = False  # record which experts are used; this slows the engine down
    spare_ram: float = RAM_MARGIN  # bytes to leave free for the system
    allow_ssd: bool = False  # let weights that do not fit in RAM be read from the SSD, on purpose
    free_ram: float | None = None  # bytes to leave free before the engine starts, to imitate a PC with less RAM


@dataclass(frozen=True)
class Suite:
    model: Model
    runs: list[Run]
    engine: str = "llama.cpp"


def load_suite(path) -> Suite:
    """Read a TOML suite: [model], [base] and [workload] shared by all, then one [[run]] per configuration."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    files = {key: os.path.expandvars(value) for key, value in data["model"].items()}
    model, engine = read_model(files["path"]), data.get("engine", "llama.cpp")
    runs = []
    for entry in data["run"]:
        settings = {**data.get("base", {}), **entry}
        name, holdout, trace = settings.pop("name"), settings.pop("holdout", False), settings.pop("trace", False)
        spare, allow_ssd = settings.pop("spare_ram_gb", RAM_MARGIN / 1e9) * 1e9, settings.pop("allow_ssd", False)
        free = settings.pop("free_ram_gb", None)
        workload = {**WORKLOAD, **data.get("workload", {}), **settings.pop("workload", {})}
        config = _strata_config(files, settings) if engine == "strata" else _config(model, files, settings)
        if allow_ssd and config.load_mode not in ("auto", "mmap"):
            raise ValueError(f"{name}: allow_ssd needs a load_mode that maps the file, not {config.load_mode!r}")
        if free and not allow_ssd:
            raise ValueError(f"{name}: free_ram_gb needs allow_ssd = true, because the model may no longer fit")
        runs.append(Run(name, config, workload, holdout, trace, spare, allow_ssd, free * 1e9 if free else None))
    names = [run.name for run in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: every run needs its own name")
    return Suite(model, runs, engine)


def _config(model, files, settings) -> LlamaConfig:
    if settings.get("cpu_layers") == "all":
        settings["cpu_layers"] = list(model.expert_layer_bytes)
    if "vram_for_experts_gib" in settings:
        budget = int(settings.pop("vram_for_experts_gib") * 2**30)
        placement = place_experts(model, budget, settings.pop("policy", "loop-first"))
        settings["cpu_layers"] = cpu_layers(placement.experts, model.n_expert)
    if "expert_layers_on_gpu" in settings:
        by_visits = sorted(model.expert_layer_bytes, key=lambda layer: (-model.visits[layer], layer))
        settings["cpu_layers"] = sorted(by_visits[settings.pop("expert_layers_on_gpu") :])
    if "ngram" in files:
        settings["extra"] = ["--ple", files["ngram"], *settings.get("extra", [])]
    if settings.pop("draft", False):
        settings["draft"] = files["draft"]
    _refuse_unknown(settings, LlamaConfig)
    settings = {key: tuple(value) if isinstance(value, list) else value for key, value in settings.items()}
    return LlamaConfig(model=files["path"], **settings)


def _strata_config(files, settings) -> StrataConfig:
    _refuse_unknown(settings, StrataConfig)
    return StrataConfig(files["path"], files["ngram"], files["prepared"], files["pack"], **settings)


def _refuse_unknown(settings, config) -> None:
    if unknown := settings.keys() - {f.name for f in fields(config)}:
        raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")


def run_suite(suite: Suite, engine, out_dir, log_dir, retry_failed=False, say=lambda text: None) -> None:
    out_dir, log_dir = Path(out_dir), Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for run in suite.runs:
        path = out_dir / f"{result_name(run.name, engine.name, engine.version, asdict(run.config), run.workload, run.trace, run.free_ram)}.json"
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
        missing = ram_needed(suite.model, run.config) - (run.free_ram or free_ram())
        say(f"{run.name}: running" + (f", {missing / 1e9:.1f} GB short of RAM, so the SSD will be used" if run.allow_ssd and missing > 0 else ""))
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
        "allow_ssd": run.allow_ssd,
        "spare_ram_bytes": run.spare_ram,
        "config": asdict(run.config),
        "workload": run.workload,
        "command": engine.command(run.config, port),
        "requests": [],
    }
    env = dict(engine.env)
    if run.trace:
        result["trace_file"] = env["LLAMA_MOE_CACHE_TRACE"] = str(Path(log_path).with_suffix(".trace"))
    try:
        _check_ram(model, run)
        result["free_ram_before_bytes"] = run.free_ram or free_ram()
        with hold_ram(run.free_ram) if run.free_ram else nullcontext(), _start(engine, result["command"], port, log_path, env) as process:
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
                    result["requests"] += _ask_together(process, kind, repetition, work)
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
        result["error"] = str(e).replace(str(Path.home()), "~")  # results are published
    if Path(log_path).exists():
        result["engine_log"] = engine.parse_log(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    return result


def run_quality(suite: Suite, name: str, engine, n: int, log_dir) -> dict:
    """Ask n short questions with known answers, using the named run of a suite."""
    run = next((run for run in suite.runs if run.name == name), None)
    if run is None:
        raise ValueError(f"no run called {name!r} in this suite")
    _check_ram(suite.model, run)
    _stay_awake()
    port, rows = _free_port(), []
    with _start(engine, engine.command(run.config, port), port, Path(log_dir) / "quality.log", engine.env) as process:
        for question in make_questions(n):
            cool_down(82, 60)
            answer = _ask(process, question.prompt, 400)
            rows.append({**asdict(question), "reply": answer.text, "right": grade(answer.text, question.answer), "finish": answer.finish_reason})
    return {"name": name, "config": asdict(run.config), "engine_version": engine.version, **score(rows), "rows": rows}


def _start(engine, command, port, log_path, env) -> EngineProcess:
    return EngineProcess(command, port, log_path, env, cwd=getattr(engine, "cwd", None))


def _check_ram(model: Model, run: Run) -> None:
    # a mapped file does not need to fit: Windows reads the missing parts from the SSD again
    needed = ENGINE_RAM if run.allow_ssd else ram_needed(model, run.config)
    ensure_free_ram(needed, run.spare_ram)


def _ask_together(process, kind, repetition, work) -> list[dict]:
    """Every user sends a different prompt at the same moment."""
    seeds = [repetition + 1000 * user for user in range(work["users"])]
    with ThreadPoolExecutor(work["users"]) as pool:
        answers = list(pool.map(lambda seed: _ask(process, make_prompt(kind, work["prompt_tokens"], seed), work["output_tokens"]), seeds))
    return [{**_request(kind, repetition, answer), "user": user, "prompt_seed": seed} for user, (seed, answer) in enumerate(zip(seeds, answers), 1)]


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


def result_name(name: str, engine: str, version: str, config: dict, workload: dict, trace: bool = False, free_ram: float | None = None) -> str:
    """The same settings always give the same file name, wherever the model files are stored."""
    settings = {key: [_base_name(v) for v in value] if key == "extra" else _base_name(value) for key, value in config.items()}
    workload = {key: value for key, value in workload.items() if (key, value) != ("users", 1)}
    identity = json.dumps([engine, version, settings, workload, trace, *([free_ram] if free_ram else [])], sort_keys=True)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{slug}-{hashlib.sha256(identity.encode()).hexdigest()[:10]}"


def _base_name(value):
    return re.split(r"[\\/]", value)[-1] if isinstance(value, str) else value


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
