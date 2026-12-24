import json
import sys
from contextlib import nullcontext
from dataclasses import asdict, replace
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


@pytest.fixture(autouse=True)
def plenty_of_ram(monkeypatch):
    """The result must not depend on what else is running on the PC."""
    monkeypatch.setattr("tierserve.engines.base.free_ram", lambda: 64_000_000_000)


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


def test_suite_can_name_the_number_of_gpu_layers(tmp_path, suite):
    def cpu_layers(count):
        path = tmp_path / "layers.toml"
        path.write_text((tmp_path / "suite.toml").read_text().replace("vram_for_experts_gib = 0.0000012", f"expert_layers_on_gpu = {count}"))
        return load_suite(path).runs[1].config.cpu_layers

    assert cpu_layers(0) == (0, 1, 2)
    assert cpu_layers(1) == (0, 2)  # the looped layer first
    assert cpu_layers(2) == (2,)
    assert cpu_layers(3) == ()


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


def test_the_folder_a_model_is_in_does_not_matter(suite):
    def name(path):
        config = replace(suite.runs[0].config, model=path, extra=("--ple", path))
        return runner.result_name("r", FakeEngine.name, FakeEngine.version, asdict(config), suite.runs[0].workload)

    assert name("C:/data/m.gguf") == name("D:\\other\\m.gguf") != name("C:/data/n.gguf")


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
    def refuse(needed, margin):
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


def add(suite_file, text):
    suite_file.write_text(suite_file.read_text() + text)
    return load_suite(suite_file)


def test_ram_rule_is_strict_unless_a_run_says_otherwise(tmp_path, suite, monkeypatch):
    asked = []
    monkeypatch.setattr(runner, "ensure_free_ram", lambda needed, margin: asked.append((needed, margin)))
    suite = add(tmp_path / "suite.toml", 'spare_ram_gb = 0.5\nallow_ssd = true\n')
    run_suite(suite, FakeEngine(), tmp_path / "raw", log_dir=tmp_path)
    weights = 2560 + 320
    assert asked == [(weights + runner.ENGINE_RAM, 1.5e9), (runner.ENGINE_RAM, 0.5e9)]
    assert results(tmp_path / "raw")["looped layers first"]["allow_ssd"] is True


def test_overflowing_to_the_ssd_needs_a_mapped_file(tmp_path, suite):
    with pytest.raises(ValueError, match="load_mode"):
        add(tmp_path / "suite.toml", 'allow_ssd = true\nload_mode = "none"\n')


def test_a_run_can_imitate_a_pc_with_less_ram(tmp_path, suite, monkeypatch):
    held, said = [], []
    monkeypatch.setattr(runner, "hold_ram", lambda free: held.append(free) or nullcontext())
    run_suite(suite, FakeEngine(), tmp_path / "raw", log_dir=tmp_path)
    before = set((tmp_path / "raw").iterdir())
    less = add(tmp_path / "suite.toml", "allow_ssd = true\nfree_ram_gb = 0.4\n")
    run_suite(less, FakeEngine(), tmp_path / "raw", log_dir=tmp_path, say=said.append)
    assert held == [0.4e9]
    new = set((tmp_path / "raw").iterdir()) - before  # it does not count as the run with all the RAM
    assert [json.loads(path.read_text())["free_ram_before_bytes"] for path in new] == [0.4e9]
    assert any("0.1 GB short of RAM" in line for line in said)
    with pytest.raises(ValueError, match="allow_ssd"):
        add(tmp_path / "suite.toml", '[[run]]\nname = "x"\nfree_ram_gb = 0.4\n')


def test_a_second_model_file_is_passed_to_the_engine(tmp_path, suite):
    path = tmp_path / "suite.toml"
    path.write_text(path.read_text().replace("[base]", 'ngram = "table.gguf"\n\n[base]'))
    assert load_suite(path).runs[0].config.extra == ("--ple", "table.gguf")


def test_several_users_ask_at_the_same_time(tmp_path, suite):
    suite = add(tmp_path / "suite.toml", "parallel = 2\nworkload = { users = 2, repetitions = 1 }\n")
    run_suite(suite, FakeEngine(), tmp_path / "raw", log_dir=tmp_path)
    run = results(tmp_path / "raw")["looped layers first"]
    assert [r["user"] for r in run["requests"]] == [1, 2, 1, 2]
    assert run["requests"][0]["prompt_seed"] != run["requests"][1]["prompt_seed"]


def test_report_shows_median_spread_and_failures(suite, tmp_path):
    run_suite(suite, FakeEngine({"all in RAM": ["--fail-load"]}), tmp_path / "raw", log_dir=tmp_path)
    text = table(tmp_path / "raw")
    assert "| looped layers first | 500.0 (500.0-500.0) |" in text
    assert "| all in RAM | failed" in text
    assert len({line.count("|") for line in text.splitlines()}) == 1  # every row has every column
