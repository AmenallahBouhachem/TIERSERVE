"""Choose how to run a model on this PC, before downloading it."""

from dataclasses import dataclass

from tierserve.costmodel import Speeds, hit_rate, kv_bytes, place_experts, seconds_per_token, work_per_token
from tierserve.engines.llamacpp import cpu_layers
from tierserve.gguf_meta import Model

GIB, MIB = 2**30, 2**20

# Expert-cache hit rates by share of experts cached, measured by others. Used together with our own.
# Qwen4-35B GSQ-RCO: a Strata community report of 2026-12-06 on a Radeon R9700, so another engine's cache.
PUBLISHED_HITS = {"qwen4exp": [(0.114, 0.671), (0.137, 0.705), (0.457, 0.928), (0.547, 0.953)]}


class CannotRun(Exception):
    """No configuration fits."""


@dataclass(frozen=True)
class Machine:
    vram: int  # bytes that can be used
    ram: int
    gpu_overhead: dict[str, int]  # the engine's own GPU memory, by model architecture
    engine_ram: int  # the engine's own RAM
    speeds: Speeds
    hit_curves: dict[str, list]  # measured points, by model architecture
    cpu_shares: dict[float, float]  # share of the misses given to the CPU -> how much of the hit rate is left

    def curve(self, arch: str) -> list:
        """Points for this kind of model, or those of every measured model if it is new."""
        known = [*self.hit_curves.get(arch, []), *PUBLISHED_HITS.get(arch, [])]
        return known or [point for points in self.hit_curves.values() for point in points]

    def overhead(self, arch: str) -> int:
        return self.gpu_overhead.get(arch, max(self.gpu_overhead.values()))


@dataclass(frozen=True)
class Plan:
    model: Model
    settings: dict
    vram: int
    ram: int
    kv: int
    ssd_share: float  # share of the experts kept outside VRAM that does not fit in RAM either
    tokens_per_second: float
    reason: str


def choose(models: list[Model], machine: Machine, context: int, users: int = 1, kv: str = "q8_0", prefer: str = "speed") -> Plan:
    """The fastest plan; with prefer="quality", the largest build that needs no SSD reads."""
    plans, missing = [], []
    for model in models:
        cache = users * kv_bytes(model, context, kv)
        fixed = model.group_bytes.get("dense", 0) + cache + machine.overhead(model.arch)
        if fixed > machine.vram:
            missing.append(fixed - machine.vram)
            continue
        plans.append(max(ways(model, machine, context, users, kv), key=lambda plan: plan.tokens_per_second))
    if not plans:
        raise CannotRun(f"needs {min(missing) / GIB:.2f} GiB more GPU memory, even with every expert in RAM; try a shorter context")
    if prefer == "quality":
        in_memory = [plan for plan in plans if not plan.ssd_share]
        if in_memory:
            return max(in_memory, key=lambda plan: plan.model.file_bytes)
    return max(plans, key=lambda plan: plan.tokens_per_second)


def ways(model: Model, machine: Machine, context: int, users: int = 1, kv: str = "q8_0") -> list[Plan]:
    """Every arrangement worth trying: layers of experts on the GPU, a GPU cache for the others, or both."""
    kv_size = users * kv_bytes(model, context, kv)
    fixed = model.group_bytes.get("dense", 0) + kv_size + machine.overhead(model.arch)
    free = machine.vram - fixed
    sizes, visits = model.expert_layer_bytes, model.visits
    curve = machine.curve(model.arch)

    def plan(on_gpu, cache_mib=0, cpu_share=0.0):
        layers = tuple(i for i in sizes if i not in on_gpu)
        outside = sum(sizes[i] for i in layers)
        other_ram = model.group_bytes.get("embedding", 0) + machine.engine_ram
        in_ram = min(1.0, max(0, machine.ram - other_ram) / outside) if outside else 1.0
        hits = hit_rate(curve, cache_mib * MIB / outside) * machine.cpu_shares[cpu_share] if cache_mib else None
        # RAM is a second, larger cache: it keeps the experts that are used most, so few reads need the SSD
        work = work_per_token(model, layers, hits, cpu_share, from_ssd=1 - hit_rate(curve, in_ram))
        return Plan(
            model=model,
            settings={
                "context": context * users,
                "parallel": users,
                "kv": kv,
                "cpu_layers": layers,
                "moe_cache_mib": cache_mib,
                "moe_cache_cpu_share": cpu_share,
            },
            vram=fixed + sum(sizes[i] for i in on_gpu) + cache_mib * MIB,
            ram=int(outside * in_ram) + other_ram,
            kv=kv_size,
            ssd_share=1 - in_ram,
            tokens_per_second=1 / seconds_per_token(work, machine.speeds),
            reason=_reason(len(on_gpu), cache_mib, cpu_share, 1 - in_ram, bool(layers)),
        )

    fitting = set(sizes) - set(cpu_layers(place_experts(model, free, "loop-first").experts, model.n_expert))
    order = sorted(fitting, key=lambda layer: (-visits[layer], layer))
    found = [plan(order)]
    if len(order) == len(sizes):
        return found
    for count in range(len(order), -1, -1):
        cache_mib = (free - sum(sizes[i] for i in order[:count])) // MIB
        if cache_mib > 0:
            found += [plan(order[:count], cache_mib, share) for share in machine.cpu_shares]
    return found


def _reason(on_gpu, cache_mib, cpu_share, on_ssd, has_cpu_layers) -> str:
    if not has_cpu_layers:
        return "the whole model fits in GPU memory"
    parts = []
    if on_gpu:
        parts.append(f"{on_gpu} layers of experts on the GPU, chosen by how often they run")
    if cache_mib:
        parts.append(f"a {cache_mib} MiB GPU cache for the most used {'of the other ' if on_gpu else ''}experts")
        parts.append(f"the CPU computes {cpu_share:.0%} of the misses" if cpu_share else "misses are copied to the GPU")
    else:
        parts.append("the CPU computes the other experts")
    if on_ssd > 0:
        parts.append(f"{on_ssd:.0%} of the experts outside the GPU do not fit in RAM; the least used ones are read from the SSD when needed")
    return "; ".join(parts)
