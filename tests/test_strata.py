import json

import pytest
from gguf_builder import looped_model

from tierserve.bench.runner import load_suite, ram_needed
from tierserve.engines.base import EngineError
from tierserve.engines.strata import Strata, StrataConfig, parse_log

LOG = """
strata generate: expert cache 666 slots, 0.62 GiB of VRAM; policy is
strata generate: resident RAM mode: 8.17 GiB of experts in RAM (pageable), 666 in the GPU cache; adaptive swaps
strata serve: decode expert cache hit rate: 19.9% (255 hits / 1280 lookups)
strata serve: resident RAM: 8.17 GiB of experts in RAM, 0 exchanged with the VRAM tier, 46 blob reads from the file
strata serve: decode expert cache hit rate: 52.1% (12464 hits / 23945 lookups); 6775 more read by the GPU over PCIe or from another GPU (22.1% of all 30720 routed)
strata serve: resident RAM: 8.17 GiB of experts in RAM, 1442 exchanged with the VRAM tier, 575 blob reads from the file
"""


@pytest.fixture
def folder(tmp_path):
    """The parts of a Strata installation that are used, with one prepared model."""
    (tmp_path / "terminal/current/python").mkdir(parents=True)
    (tmp_path / "terminal/current/VERSION").write_text("0.1.93\n")
    (tmp_path / "models/packs/toy-iq2/tokenizer").mkdir(parents=True)
    prepared = tmp_path / "models/models/toy/prepared/IQ2"
    prepared.mkdir(parents=True)
    (prepared / "trunk-IQ2.gguf").touch()
    (prepared / "expert-profile.bin").touch()
    return tmp_path


def config(**settings):
    return StrataConfig(model="C:/m/a.gguf", ngram="C:/m/table.gguf", prepared="toy/prepared/IQ2", pack="toy-iq2", **settings)


def written(folder, **settings):
    engine = Strata(folder)
    command = engine.command(config(**settings), 8123)
    return command, json.loads(open(command[command.index("--config") + 1], encoding="utf-8").read())


def value(args, flag):
    return args[args.index(flag) + 1]


def test_command_starts_the_server_with_a_settings_file(folder):
    command, settings = written(folder, prefill=512, expert_cache="850", vram_reserve_mib=0, context=8192)
    assert command[1:3] == ["-m", "serve.server"] and value(command, "--port") == "8123" and value(command, "--host") == "127.0.0.1"
    args = settings["args"]
    assert (value(args, "--prefill"), value(args, "--expert-cache"), value(args, "--max-context")) == ("512", "850", "8192")
    assert value(args, "--native").endswith("trunk-IQ2.gguf") and value(args, "--ple-gguf") == "C:/m/table.gguf"
    assert value(args, "--expert-profile").endswith("expert-profile.bin")


def test_drafting_is_off_unless_asked_for(folder):
    _, off = written(folder)
    assert (value(off["args"], "--suffix-draft"), value(off["args"], "--lookup-max-t")) == ("0", "0")
    _, on = written(folder, lookup=True)
    assert "--suffix-draft" not in on["args"]


def test_ram_modes(folder):
    _, copied = written(folder, experts="ram", headroom_gib=0.5)
    assert "--resident-experts" in copied["args"]
    assert copied["env"] == {"STRATA_RESIDENT_HEADROOM_GIB": "0.5", "STRATA_RESIDENT_PIN": "0"}
    _, mapped = written(folder, experts="file")
    assert "--mmap-experts" in mapped["args"] and mapped["env"] == {}
    _, own = written(folder, experts="auto")
    assert not {"--mmap-experts", "--resident-experts"} & set(own["args"])
    with pytest.raises(ValueError, match="experts"):
        written(folder, experts="tape")


def test_a_model_that_was_not_prepared_is_a_clear_error(folder):
    with pytest.raises(EngineError, match="strata launch"):
        Strata(folder).command(StrataConfig(model="a", ngram="b", prepared="toy/prepared/IQ9", pack="toy-iq2"), 1)
    with pytest.raises(EngineError, match="no Strata"):
        Strata(folder / "nothing")


def test_log_gives_cache_counts_and_ssd_reads():
    found = parse_log(LOG)
    assert (found["cache_hits"], found["cache_misses"], found["gpu_over_pcie"]) == (255 + 12464, 1025 + 11481, 6775)
    assert (found["gpu_experts"], found["ram_experts_gib"], found["experts_read_from_ssd"]) == (666, 8.17, 575)
    assert parse_log("")["cache_hits"] == 0


def test_suite_can_use_strata(tmp_path):
    (tmp_path / "m.gguf").write_bytes(looped_model())
    path = tmp_path / "s.toml"
    path.write_text(f"""
engine = "strata"
[model]
path = "{(tmp_path / 'm.gguf').as_posix()}"
ngram = "table.gguf"
prepared = "toy/prepared/IQ2"
pack = "toy-iq2"
[base]
prefill = 512
[[run]]
name = "x"
expert_cache = "850"
""")
    suite = load_suite(path)
    assert suite.engine == "strata" and suite.runs[0].config.prefill == 512
    # Strata decides by itself how many experts it copies, so only the embedding and the engine have to fit
    assert ram_needed(suite.model, suite.runs[0].config) == 320 + 500_000_000
    path.write_text(path.read_text() + "threadz = 3\n")
    with pytest.raises(ValueError, match="threadz"):
        load_suite(path)
