import json
import sys
from pathlib import Path

import pytest
from gguf_builder import looped_model

from tierserve.bench import runner
from tierserve.bench.report import table
from tierserve.bench.runner import load_suite, run_suite
from tierserve.bench.workloads import make_prompt
from tierserve.engines.base import EngineError

SUITE = """
[model]
path = "{model}"

[base]
context = 4096

[workload]
kinds = ["chat", "code"]
prompt_tokens = 200
output_tokens = 8
repetitions = 2

[[run]]
name = "all in RAM"
cpu_layers = "all"

[[run]]
name = "looped layers first"
vram_for_experts_gib = 0.0000012
"""


class FakeEngine:
    """Runs the fake server; `trouble` maps a run name to extra arguments."""

    name, version = "fake", "1"

    def __init__(self, trouble=None):
        self.trouble, self.started = trouble or {}, []

    def command(self, config, port):
        run_name = "all in RAM" if len(config.cpu_layers) == 3 else "looped layers first"
        self.started.append(run_name)
        extra = self.trouble.get(run_name, ["--reply", "42"])
        return [sys.executable, "-m", "tierserve.engines.fake", "--port", str(port), *extra]

    env = {}

    def parse_log(self, log):
        return {}


@pytest.fixture
def suite(tmp_path):
    (tmp_path / "m.gguf").write_bytes(looped_model())
    path = tmp_path / "suite.toml"
    path.write_text(SUITE.format(model=(tmp_path / "m.gguf").as_posix()))
    return load_suite(path)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(runner, "cool_down", lambda *args: None)
    monkeypatch.setattr(runner, "profile", lambda: {"cpu": "test"})
    monkeypatch.setattr(runner, "gpu", lambda: None)


def results(folder):
    return {r["name"]: r for r in (json.loads(p.read_text()) for p in folder.glob("*.json"))}


def test_prompts_are_unique_and_repeatable():
    first = make_prompt("chat", 1000, seed=1)
    assert first == make_prompt("chat", 1000, seed=1)
    assert first[:40] != make_prompt("chat", 1000, seed=2)[:40]  # so that a prompt cache cannot help
    assert 600 < len(first.split()) < 1000


def test_unknown_workload_is_refused():
    with pytest.raises(ValueError, match="poetry"):
        make_prompt("poetry", 100, seed=1)


def test_suite_turns_vram_into_a_layer_choice(suite):
    assert suite.runs[0].config.cpu_layers == (0, 1, 2)
    assert suite.runs[1].config.cpu_layers == (0, 2)  # layer 1 runs three times, so it goes to the GPU


def test_misspelled_setting_is_refused(tmp_path):
    (tmp_path / "m.gguf").write_bytes(looped_model())
    path = tmp_path / "s.toml"
    path.write_text(SUITE.format(model=(tmp_path / "m.gguf").as_posix()) + "\nthreds = 4\n")
    with pytest.raises(ValueError, match="threds"):
        load_suite(path)


def test_writes_one_complete_file_per_run(suite, tmp_path):
    run_suite(suite, FakeEngine(), tmp_path / "raw", log_dir=tmp_path)
    found = results(tmp_path / "raw")
    assert set(found) == {"all in RAM", "looped layers first"}
    run = found["all in RAM"]
    assert run["status"] == "ok"
    assert len(run["requests"]) == 4  # 2 kinds x 2 repetitions, without the warm-up
    assert {r["kind"] for r in run["requests"]} == {"chat", "code"}
    assert run["requests"][0]["decode_tps"] == 500
    for key in ("engine", "engine_version", "command", "config", "model_sha256", "hardware", "memory", "disk_read_bytes", "started_at"):
        assert key in run, key


def test_resumes_without_repeating_finished_runs(suite, tmp_path):
    run_suite(suite, FakeEngine(), tmp_path / "raw", log_dir=tmp_path)
    again = FakeEngine()
    run_suite(suite, again, tmp_path / "raw", log_dir=tmp_path)
    assert again.started == []


def test_a_crash_is_recorded_and_the_next_run_still_happens(suite, tmp_path):
    engine = FakeEngine({"all in RAM": ["--reply", "42", "--crash-after", "3"]})
    run_suite(suite, engine, tmp_path / "raw", log_dir=tmp_path)
    found = results(tmp_path / "raw")
    assert found["all in RAM"]["status"] == "failed" and found["all in RAM"]["error"]
    assert found["looped layers first"]["status"] == "ok"


def test_failed_runs_are_retried_only_when_asked(suite, tmp_path):
    run_suite(suite, FakeEngine({"all in RAM": ["--fail-load"]}), tmp_path / "raw", log_dir=tmp_path)
    again = FakeEngine()
    run_suite(suite, again, tmp_path / "raw", log_dir=tmp_path)
    assert again.started == []
    run_suite(suite, again, tmp_path / "raw", log_dir=tmp_path, retry_failed=True)
    assert again.started == ["all in RAM"]
    assert results(tmp_path / "raw")["all in RAM"]["status"] == "ok"


def test_wrong_answers_are_not_timed(suite, tmp_path):
    run_suite(suite, FakeEngine({"all in RAM": ["--reply", "GGGG"]}), tmp_path / "raw", log_dir=tmp_path)
    run = results(tmp_path / "raw")["all in RAM"]
    assert run["status"] == "failed" and "wrong answer" in run["error"]
    assert run["requests"] == []


def test_low_ram_is_recorded_as_a_failure(suite, tmp_path, monkeypatch):
    def refuse(needed):
        raise EngineError("not enough free RAM")

    monkeypatch.setattr(runner, "ensure_free_ram", refuse)
    run_suite(suite, FakeEngine(), tmp_path / "raw", log_dir=tmp_path)
    assert list(tmp_path.glob("*.log")) == []  # the engine was never launched
    assert "not enough free RAM" in results(tmp_path / "raw")["all in RAM"]["error"]


def test_trace_runs_save_a_trace_and_are_marked(tmp_path, suite):
    path = tmp_path / "suite.toml"
    path.write_text(path.read_text() + 'trace = true\nholdout = true\n')
    run_suite(load_suite(path), FakeEngine(), tmp_path / "raw", log_dir=tmp_path)
    found = results(tmp_path / "raw")
    assert Path(found["looped layers first"]["trace_file"]).read_bytes() == b"MCT1"
    assert found["looped layers first"]["holdout"] is True
    assert "trace_file" not in found["all in RAM"] and found["all in RAM"]["holdout"] is False


def test_report_shows_median_spread_and_failures(suite, tmp_path):
    run_suite(suite, FakeEngine({"all in RAM": ["--fail-load"]}), tmp_path / "raw", log_dir=tmp_path)
    text = table(tmp_path / "raw")
    assert "| looped layers first | 500.0 (500.0-500.0) |" in text
    assert "| all in RAM | failed" in text
