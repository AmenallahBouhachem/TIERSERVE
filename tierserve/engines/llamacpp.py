"""Settings for llama.cpp's llama-server, and what its log says."""

import os
import re
import subprocess
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from tierserve.engines.base import EngineError

KV_TYPES = {"fp16": "f16", "fp8": "f8_e4m3", "q8_0": "q8_0", "q4_0": "q4_0"}


@dataclass(frozen=True)
class LlamaConfig:
    model: str
    draft: str | None = None
    context: int = 8192
    kv: str = "q8_0"
    cpu_layers: tuple[int, ...] = ()  # layers whose experts stay in RAM
    moe_cache_mib: int = 0
    moe_cache_cpu_share: float = 0.0
    threads: int = 6
    batch: int = 2048
    ubatch: int = 512
    op_offload: bool = True
    load_mode: str = "auto"
    parallel: int = 1
    extra: tuple[str, ...] = ()

    def command(self, executable: str, port: int) -> list[str]:
        if self.kv not in KV_TYPES:
            raise ValueError(f"unknown KV format {self.kv!r}, use one of {tuple(KV_TYPES)}")
        kv = KV_TYPES[self.kv]
        args = [executable, "-m", self.model, "--host", "127.0.0.1", "--port", str(port)]
        args += ["-ngl", "99", "--fit", "off", "-fa", "on", "-c", str(self.context), "-np", str(self.parallel)]
        args += ["-ctk", kv, "-ctv", kv, "-t", str(self.threads), "-b", str(self.batch), "-ub", str(self.ubatch)]
        args += ["-lm", self.load_mode, "-cram", "0", "--jinja", "--metrics", "-lv", "4"]
        if self.cpu_layers:
            layers = "|".join(map(str, self.cpu_layers))
            args += ["-ot", rf"blk\.({layers})\.ffn_.*_exps\.=CPU"]
        if self.moe_cache_mib:
            args += ["--moe-cache-mib", str(self.moe_cache_mib), "--moe-cache-cpu-share", str(self.moe_cache_cpu_share)]
        if not self.op_offload:
            args += ["--no-op-offload"]
        if self.draft:
            args += ["-md", self.draft, "-ngld", "99"]
        return args + list(self.extra)


class LlamaCpp:
    """An unpacked llama.cpp release. Extra folders hold libraries such as the CUDA runtime."""

    name = "llama.cpp"

    def __init__(self, folder, *library_folders):
        found = [p for p in Path(folder).rglob("llama-server*") if p.stem == "llama-server"]
        if not found:
            raise EngineError(f"no llama-server in {folder}")
        self.executable = str(found[0])
        self.env = {"PATH": os.pathsep.join([*map(str, library_folders), os.environ["PATH"]])}

    @cached_property
    def version(self) -> str:
        out = subprocess.run([self.executable, "--version"], capture_output=True, text=True, timeout=60, env={**os.environ, **self.env})
        match = re.search(r"version: (.+)", out.stdout + out.stderr)
        return match[1].strip() if match else "unknown"

    def command(self, config, port: int) -> list[str]:
        return config.command(self.executable, port)

    def parse_log(self, log: str) -> dict:
        return parse_log(log)


def cpu_layers(experts_in_vram: dict[int, int], n_expert: int) -> tuple[int, ...]:
    """llama.cpp places whole layers, so a layer that only partly fits stays in RAM."""
    return tuple(layer for layer, count in sorted(experts_in_vram.items()) if count < n_expert)


def parse_log(log: str) -> dict:
    """GPU memory at load, and expert-cache counts (written when the server exits)."""

    def total(kind):
        return round(sum(float(x) for x in re.findall(rf"CUDA\d+ {kind} buffer size =\s*([\d.]+) MiB", log)), 2)

    counts = re.findall(r"llama_moe_cache: ubatch .*?hits = (\d+), misses = (\d+)(?: \((\d+) on the CPU\))?", log)
    return {
        "gpu_model_mib": total("model"),
        "gpu_kv_mib": total("KV"),
        "gpu_state_mib": total("RS"),
        "gpu_compute_mib": total("compute"),
        "cache_hits": sum(int(c[0]) for c in counts),
        "cache_misses": sum(int(c[1]) for c in counts),
        "cache_cpu": sum(int(c[2] or 0) for c in counts),
    }
