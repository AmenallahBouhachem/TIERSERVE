import json
import signal
import sys

import pytest
from gguf_builder import looped_model

from tierserve import cli
from tierserve.client import chat
from tierserve.costmodel import kv_bytes
from tierserve.engines.base import free_port
from tierserve.gguf_meta import read_model

CALIBRATION = {
    "calibrated_on": ["toy.gguf"],
    "hardware": {"gpu": {"name": "NVIDIA GeForce GTX 1650"}},
    "speeds": {"cpu": 1e10, "gpu": 6e10, "pcie": 1.2e10, "ssd": 1e9, "overlap": 0.75},
    "hit_curves": {"toy": [[0.1, 0.5], [0.3, 0.8]]},
    "cpu_shares": {"0.0": 1.0, "0.5": 0.9},
    "gpu_overhead_mib": {"toy": 1},
}


class FakeEngine:
    name, version, env = "fake", "1", {}

    def command(self, config, port):
        self.config = config
        return [sys.executable, "-m", "tierserve.engines.fake", "--port", str(port), "--reply", "served"]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A tiny model, a calibration and a fake engine, on a PC with a known card and plenty of RAM."""
    monkeypatch.setenv("TIERSERVE_DATA", str(tmp_path))
    monkeypatch.setattr("tierserve.engines.base.free_ram", lambda: 64_000_000_000)
    monkeypatch.setattr("tierserve.hardware.gpu", lambda: {"name": "NVIDIA GeForce GTX 1650", "free_mib": 3900})
    engine = FakeEngine()
    monkeypatch.setattr(cli, "_engine", lambda folder, name: engine)
    (tmp_path / "toy.gguf").write_bytes(looped_model())
    (tmp_path / "calibration.json").write_text(json.dumps(CALIBRATION))
    return engine, [str(tmp_path / "toy.gguf"), "--calibration", str(tmp_path / "calibration.json")]


def test_plan_warns_when_the_speeds_are_from_another_pc(setup, monkeypatch, capsys):
    _, options = setup
    assert cli.main(["plan", *options]) == 0
    assert "note" not in capsys.readouterr().out
    monkeypatch.setattr("tierserve.hardware.gpu", lambda: {"name": "NVIDIA GeForce RTX 3060", "free_mib": 11000})
    assert cli.main(["plan", *options]) == 0
    assert "measured on a PC with a NVIDIA GeForce GTX 1650" in capsys.readouterr().out
    monkeypatch.setattr("tierserve.hardware.gpu", lambda: None)
    assert cli.main(["plan", *options, "--vram", "11"]) == 0
    assert "rough guess" in capsys.readouterr().out


def test_plan_prints_a_command_that_can_be_pasted(setup, capsys):
    _, options = setup
    room = 3 * 2**20
    assert cli.main(["plan", *options, "--context", "10", "--vram", str(room / 2**30)]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("  command"))
    assert "llama-server" in line and "-c 10 " in line and "-ngl 99" in line


def test_plan_shows_the_name_of_the_file_and_not_its_folder(setup, capsys):
    _, options = setup
    assert cli.main(["plan", *options]) == 0
    assert capsys.readouterr().out.startswith("toy.gguf: about ")


def test_typed_commands_quote_only_what_a_shell_would_change():
    assert cli._as_typed(["-ot", r"blk\.(0|1)\.x=CPU", "-c", "10"]) == r'-ot "blk\.(0|1)\.x=CPU" -c 10'


def test_serve_plans_starts_the_engine_and_answers(setup, monkeypatch, capsys):
    engine, options = setup
    port, answers = free_port(), []

    def run(app, host, port, **_):
        """Instead of the web server: ask the engine behind the app, as a request would."""
        answers.append(chat(app.state.gateway.engine.url, [{"role": "user", "content": "hello"}], max_tokens=1).text.strip())

    monkeypatch.setattr("uvicorn.run", run)
    assert cli.main(["serve", *options, "--port", str(port), "--users", "2", "--ngram", "table.gguf"]) == 0
    assert answers == ["served"]
    assert engine.config.parallel == 2 and engine.config.context == 2 * 4096 and engine.config.extra == ("--ple", "table.gguf")
    assert "ready after" in capsys.readouterr().out


def test_no_way_of_ending_serve_leaves_the_engine_running(setup, monkeypatch):
    _, options = setup
    for name in {"SIGINT", "SIGTERM", "SIGBREAK"} & set(dir(signal)):
        engines = []

        def run(app, name=name, **_):
            engines.append(app.state.gateway.engine.process)
            signal.raise_signal(getattr(signal, name))  # as uvicorn does once it has closed its connections

        monkeypatch.setattr("uvicorn.run", run)
        assert cli.main(["serve", *options, "--port", str(free_port())]) == 0
        assert not engines[0].running


def test_serve_can_use_a_run_of_a_suite(setup, monkeypatch, tmp_path, capsys):
    engine, options = setup
    monkeypatch.setattr("uvicorn.run", lambda *_, **__: None)
    suite = tmp_path / "suite.toml"
    suite.write_text(f'[model]\npath = "{(tmp_path / "toy.gguf").as_posix()}"\n[[run]]\nname = "small"\ncontext = 1234\ncpu_layers = "all"\n')
    assert cli.main(["serve", str(suite), "--run", "small", "--port", str(free_port())]) == 0
    assert engine.config.context == 1234
    assert cli.main(["serve", str(suite), "--run", "big", "--port", str(free_port())]) == 1
    assert "it has 'small'" in capsys.readouterr().err


def test_serve_refuses_what_would_be_slow_or_impossible(setup, monkeypatch, capsys):
    engine, options = setup
    assert cli.main(["serve", "hf:org/repo/model.gguf"]) == 1
    assert "one model file on this PC" in capsys.readouterr().err
    monkeypatch.setattr("tierserve.engines.base.free_ram", lambda: 1_600_000_000)
    model = read_model(options[0])
    room = model.group_bytes["dense"] + kv_bytes(model, 4096, "q8_0") + 2**20  # for everything except the experts
    assert cli.main(["serve", *options, "--vram", str((room + 100) / 2**30)]) == 1
    assert "the experts do not fit in RAM" in capsys.readouterr().err
    assert not hasattr(engine, "config")
