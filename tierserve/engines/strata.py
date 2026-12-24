"""Settings for Strata's server, and what its log says. The model must have been prepared once by `strata launch`."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from tierserve.engines.base import EngineError

EXPERTS = ("auto", "ram", "file")


@dataclass(frozen=True)
class StrataConfig:
    model: str  # the GGUF file that was prepared
    ngram: str
    prepared: str  # folder below models/models with the prepared weights
    pack: str  # folder below models/packs
    context: int = 4096
    kv: str = "int8"
    prefill: int = 4096  # largest prompt chunk; its buffers take GPU memory from the experts
    vram_reserve_mib: int = 512
    expert_cache: str = "auto"  # experts kept on the GPU
    experts: str = "auto"  # the other experts: copied to RAM as far as they fit, read through the file cache, or Strata's choice
    headroom_gib: float = 8  # RAM left free by the copy; 8 is Strata's own rule on Windows
    lookup: bool = False  # draft from repeated text
    parallel: int = 1
    load_mode: str = "auto"
    draft: str | None = None
    extra: tuple[str, ...] = ()

    @property
    def cpu_layers(self) -> tuple[int, ...]:
        """Strata copies as many experts to RAM as fit, so no layer has to be there."""
        return ()


class Strata:
    """An installed Strata Terminal, with the engine for this graphics card."""

    name = "strata"

    def __init__(self, folder):
        self.folder = Path(folder)
        self.cwd = self.folder / "terminal/current"
        if not (self.cwd / "VERSION").exists():
            raise EngineError(f"no Strata in {folder}")
        self.version = (self.cwd / "VERSION").read_text().strip()
        self.env = {"PYTHONUTF8": "1", "STRATA_HOME": str(self.folder / "home")}
        self._log = None

    def command(self, config: StrataConfig, port: int) -> list[str]:
        if config.experts not in EXPERTS:
            raise ValueError(f"unknown experts mode {config.experts!r}, use one of {EXPERTS}")
        prepared, pack = self.folder / "models/models" / config.prepared, self.folder / "models/packs" / config.pack
        trunk, profile = next(prepared.glob("trunk*.gguf"), None), next(prepared.glob("expert-profile*.bin"), None)
        if not (trunk and profile and pack.exists()):
            raise EngineError(f"{prepared} is not ready: prepare the model once with `strata launch`")
        args = ["--pack", str(pack), "--native", str(trunk), "--native-dense-gguf", str(trunk), "--ple-gguf", config.ngram]
        args += ["--expert-profile", str(profile), "--expert-cache", config.expert_cache, "--max-context", str(config.context)]
        args += ["--kv", config.kv, "--prefill", str(config.prefill), "--vram-reserve-mib", str(config.vram_reserve_mib), "--spec", "2"]
        if not config.lookup:
            args += ["--suffix-draft", "0", "--lookup-max-t", "0"]
        env = {}
        if config.experts == "ram":
            args += ["--resident-experts"]
            # not locked: Windows lets an engine lock only about half of the RAM
            env = {"STRATA_RESIDENT_HEADROOM_GIB": f"{config.headroom_gib:g}", "STRATA_RESIDENT_PIN": "0"}
        elif config.experts == "file":
            args += ["--mmap-experts"]
        runs = self.folder / "tierserve"
        runs.mkdir(exist_ok=True)
        self._log = runs / f"engine-{port}.log"
        settings = {
            "exe": "component:strata-q4-lite",
            "args": args + list(config.extra),
            "cwd": str(self.cwd),
            "tokenizer": str(pack / "tokenizer"),
            "model_name": config.pack,
            "arch": "qwen4exp_q4_lite",
            "log": str(self._log),
            "lib_dirs": [],
            "gpu": 0,
            "env": env,
            "drafting": "off",
        }
        path = runs / f"settings-{port}.json"
        path.write_text(json.dumps(settings, indent=1), encoding="utf-8")
        server = [str(self.cwd / "python/python.exe"), "-m", "serve.server", "--engine", "strata", "--config", str(path)]
        return [*server, "--host", "127.0.0.1", "--port", str(port), "--parallel", str(config.parallel)]

    def parse_log(self, log: str) -> dict:
        """The engine writes its own log, beside the server's."""
        own = self._log.read_text(encoding="utf-8", errors="replace") if self._log and self._log.exists() else ""
        return parse_log(own or log)


def parse_log(log: str) -> dict:
    counts = re.findall(r"decode expert cache hit rate: .*?\((\d+) hits / (\d+) lookups\)(?:; (\d+) more read by the GPU)?", log)

    def last(pattern, kind=float):
        found = re.findall(pattern, log)
        return kind(found[-1]) if found else None

    return {
        "cache_hits": sum(int(hits) for hits, _, _ in counts),
        "cache_misses": sum(int(lookups) - int(hits) for hits, lookups, _ in counts),
        "gpu_over_pcie": sum(int(more or 0) for _, _, more in counts),
        "gpu_experts": last(r"expert cache (\d+) slots", int),
        "ram_experts_gib": last(r"resident RAM mode: ([\d.]+) GiB of experts in RAM"),
        "experts_read_from_ssd": last(r"(\d+) blob reads from the file", int),
    }
