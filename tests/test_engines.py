import socket
import sys

import psutil
import pytest

from tierserve.client import chat
from tierserve.engines import base
from tierserve.engines.base import EngineError, EngineProcess, ensure_free_ram
from tierserve.engines.llamacpp import LlamaConfig, cpu_layers, parse_log


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake(tmp_path, *args, timeout=15):
    port = free_port()
    command = [sys.executable, "-m", "tierserve.engines.fake", "--port", str(port), *args]
    return EngineProcess(command, port, tmp_path / "engine.log", ready_timeout=timeout)


def ask(engine, text="hello", **kwargs):
    return chat(engine.url, [{"role": "user", "content": text}], **kwargs)


def test_starts_answers_and_stops(tmp_path):
    with fake(tmp_path, "--load-time", "0.3") as engine:
        pid = engine.pid
        answer = ask(engine, max_tokens=5)
        assert answer.text.split() == ["tok"] * 5
        assert answer.timings["predicted_n"] == 5
        assert 0 < answer.ttft <= answer.total
    assert not psutil.pid_exists(pid)


def test_first_token_time_is_the_engines_not_ours(tmp_path):
    with fake(tmp_path, "--prompt-tps", "1000000", "--tps", "1000") as engine:
        assert min(ask(engine, max_tokens=2).ttft for _ in range(3)) < 0.05


def test_crash_while_loading_shows_the_engine_log(tmp_path):
    with pytest.raises(EngineError, match="out of memory"):
        fake(tmp_path, "--fail-load").start()


def test_slow_start_times_out_and_leaves_nothing_running(tmp_path):
    engine = fake(tmp_path, "--load-time", "60", timeout=1.5)
    with pytest.raises(EngineError, match="not ready"):
        engine.start()
    assert not psutil.pid_exists(engine.pid)


def test_crash_during_an_answer_is_an_error_not_a_short_answer(tmp_path):
    with fake(tmp_path, "--crash-after", "3") as engine:
        with pytest.raises(EngineError):
            ask(engine, max_tokens=50)


def test_refuses_a_port_that_is_in_use(tmp_path):
    with fake(tmp_path) as running:
        with pytest.raises(EngineError, match="in use"):
            EngineProcess(running.command, running.port, tmp_path / "b.log").start()


def test_low_ram_is_refused_with_the_amount_to_free(monkeypatch):
    monkeypatch.setattr(base, "free_ram", lambda: 4_000_000_000)
    ensure_free_ram(2_000_000_000)
    with pytest.raises(EngineError, match="close programs using about 4.5 GB"):
        ensure_free_ram(7_000_000_000)


def test_llama_command():
    config = LlamaConfig(model="m.gguf", context=4096, kv="q8_0", cpu_layers=(0, 1, 23), moe_cache_mib=512, threads=6)
    command = " ".join(config.command("llama-server", 9000))
    assert "--port 9000" in command and "-c 4096" in command and "-t 6" in command
    assert r"-ot blk\.(0|1|23)\.ffn_.*_exps\.=CPU" in command
    assert "-ctk q8_0 -ctv q8_0" in command
    assert "--moe-cache-mib 512" in command
    assert "--no-op-offload" not in command and "-md" not in command


def test_llama_command_options():
    config = LlamaConfig(model="m.gguf", draft="d.gguf", op_offload=False, load_mode="none", kv="fp16")
    command = " ".join(config.command("llama-server", 9000))
    assert "--no-op-offload" in command and "-md d.gguf" in command and "-lm none" in command
    assert "-ctk f16" in command and "-ot" not in command


def test_unknown_kv_format_is_refused():
    with pytest.raises(ValueError, match="KV"):
        LlamaConfig(model="m", kv="int3").command("x", 1)


def test_only_complete_layers_stay_on_the_gpu():
    assert cpu_layers({0: 0, 1: 4, 2: 3}, n_expert=4) == (0, 2)


def test_log_parsing():
    log = """
load_tensors:        CUDA0 model buffer size =   765.21 MiB
load_tensors:   CPU_Mapped model buffer size =  7783.02 MiB
llama_kv_cache:      CUDA0 KV buffer size =   100.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =    20.50 MiB
sched_reserve:      CUDA0 compute buffer size =   512.25 MiB
sched_reserve:  CUDA_Host compute buffer size =    16.02 MiB
llama_moe_cache: ubatch <= 8: hits = 90, misses = 10 (4 on the CPU), hit rate = 90.00%, uploaded = 12.5 MiB
"""
    info = parse_log(log)
    assert info["gpu_model_mib"] == 765.21
    assert info["gpu_kv_mib"] == 120.5
    assert info["gpu_compute_mib"] == 512.25
    assert info["cache_hits"] == 90 and info["cache_misses"] == 10 and info["cache_cpu"] == 4
