"""Predict memory use and speed. Pure functions: sizes in bytes, times in seconds, no I/O."""

import math
from dataclasses import dataclass

import numpy as np

from tierserve.gguf_meta import Model

# Bytes per stored KV value. q8_0 and q4_0 are ggml blocks of 32 values plus a scale.
KV_BYTES = {"fp16": 2.0, "fp8": 1.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
POLICIES = ("loop-first", "last-layers")


@dataclass(frozen=True)
class Placement:
    experts: dict[int, int]  # layer -> number of its experts in VRAM
    bytes: int
    hit_share: float  # share of expert reads served from VRAM if all experts of a layer are equally likely


@dataclass(frozen=True)
class Work:
    """What the PC has to do for one token."""

    cpu: float  # expert bytes computed by the CPU
    gpu_alone: float  # bytes computed by the GPU while the CPU waits: other weights, and layers placed on the GPU
    gpu_shared: float  # expert bytes computed by the GPU in cached layers, while the CPU can work too
    upload: float  # expert bytes copied from RAM to the GPU
    ssd: float  # expert bytes that have to be read from the SSD first
    passes: int  # layers run, counting looped layers once per pass
    cached_passes: int  # the same, for layers that go through the GPU expert cache


@dataclass(frozen=True)
class Speeds:
    """What this PC can do: bytes per second, and fixed seconds per layer pass."""

    cpu: float
    gpu: float
    pcie: float
    ssd: float
    pass_seconds: float
    cached_pass_seconds: float


@dataclass(frozen=True)
class MemoryPlan:
    fits: bool
    shortfall: int  # bytes of VRAM missing before any expert is placed
    dense: int
    kv: int
    overhead: int
    placement: Placement
    ram_experts: int
    ram_used: int

    @property
    def vram_used(self) -> int:
        return self.dense + self.kv + self.overhead + self.placement.bytes


def expert_bytes_per_token(model: Model) -> float:
    """Expert bytes read for one token, counting looped layers once per pass."""
    visits = model.visits
    total = sum(visits[layer] * size for layer, size in model.expert_layer_bytes.items())
    return total * model.n_expert_used / model.n_expert


def dense_bytes_per_token(model: Model) -> float:
    """Bytes of the other GPU weights read for one token."""
    visits = model.visits
    return sum(size * (visits[layer] if layer is not None else 1) for layer, size in model.dense_layer_bytes.items())


def work_per_token(model: Model, cpu_layers, hit_rate=None, cpu_share=0.0, in_ram=1.0) -> Work:
    """Work for one token.

    cpu_layers: layers whose experts live in RAM.
    hit_rate:   share of their reads found in the GPU expert cache; None means there is no cache.
    cpu_share:  share of the cache misses that the CPU computes; the others are uploaded.
    in_ram:     share of those experts that fit in RAM; the others come from the SSD.
    """
    visits, used = model.visits, model.n_expert_used / model.n_expert
    from_ram = sum(visits[i] * model.expert_layer_bytes[i] for i in cpu_layers) * used
    if hit_rate is None:
        cpu, upload, missed = from_ram, 0.0, from_ram
    else:
        missed = (1 - hit_rate) * from_ram
        cpu, upload = missed * cpu_share, missed * (1 - cpu_share)
    return Work(
        cpu=cpu,
        gpu_alone=expert_bytes_per_token(model) - from_ram + dense_bytes_per_token(model),
        gpu_shared=0.0 if hit_rate is None else from_ram - cpu,
        upload=upload,
        ssd=missed * (1 - in_ram),
        passes=sum(visits),
        cached_passes=0 if hit_rate is None else sum(visits[i] for i in cpu_layers),
    )


def seconds_per_token(work: Work, speeds: Speeds) -> float:
    cpu_side = work.cpu / speeds.cpu
    gpu_side = work.gpu_shared / speeds.gpu + work.upload / speeds.pcie
    return (
        max(cpu_side, gpu_side)
        + work.gpu_alone / speeds.gpu
        + work.ssd / speeds.ssd
        + work.passes * speeds.pass_seconds
        + work.cached_passes * speeds.cached_pass_seconds
    )


def fit_speeds(observations: list[tuple[Work, float]], gpu: float, ssd: float) -> Speeds:
    """Least squares on (work, measured seconds per token), counting relative errors.

    In a cached layer only the slower side counts, and which side that is depends on the result. So
    the fit starts by assuming the GPU side, and repeats until the choice no longer changes.

    The GPU's own speed cannot be separated from the rest with runs of a single model, because every
    expert byte the CPU does not compute is computed by the GPU. So it is given, not fitted.
    """
    cpu_is_slower = [not w.cached_passes for w, _ in observations]
    for _ in range(20):
        speeds = _fit_linear(observations, cpu_is_slower, gpu, ssd)
        now = [w.cpu / speeds.cpu > w.gpu_shared / gpu + w.upload / speeds.pcie or not w.cached_passes for w, _ in observations]
        if now == cpu_is_slower:
            break
        cpu_is_slower = now
    return speeds


def _fit_linear(observations, cpu_is_slower, gpu, ssd) -> Speeds:
    rows, times = [], []
    for (w, seconds), on_cpu in zip(observations, cpu_is_slower):
        rows.append([w.cpu if on_cpu else 0, 0 if on_cpu else w.upload, w.passes, w.cached_passes])
        times.append(seconds - w.gpu_alone / gpu - w.ssd / ssd - (0 if on_cpu else w.gpu_shared / gpu))
    weight = 1 / np.array([seconds for _, seconds in observations])
    rows, times = np.array(rows, dtype=float) * weight[:, None], np.array(times) * weight
    scale = np.where(rows.max(axis=0) > 0, rows.max(axis=0), 1)
    active, solution = list(range(4)), np.zeros(4)
    while active:  # drop a part whose cost would come out negative, then fit again
        found = np.linalg.lstsq(rows[:, active] / scale[active], times, rcond=None)[0]
        if found.min() >= 0:
            solution[active] = found / scale[active]
            break
        active.pop(int(found.argmin()))
    cpu, upload, per_pass, per_cached_pass = (float(x) for x in solution)
    return Speeds(
        cpu=1 / cpu if cpu else math.inf,
        gpu=gpu,
        pcie=1 / upload if upload else math.inf,
        ssd=ssd,
        pass_seconds=per_pass,
        cached_pass_seconds=per_cached_pass,
    )


def hit_rate(curve: list[tuple[float, float]], share: float) -> float:
    """Expert-cache hit rate when `share` of the experts fits in the cache, read off measured points."""
    xs, ys = zip((0.0, 0.0), *sorted(curve), (1.0, 1.0))
    return float(np.interp(share, xs, ys))


def kv_bytes(model: Model, context: int, kv: str) -> int:
    """KV cache for one conversation. Sliding-window layers stop growing at their window."""
    heads = model.get("attention.head_count_kv", 0)
    sliding = model.get("attention.sliding_window_pattern", False)
    recurrent = model.get("attention.recurrent_layers", False)
    window = model.get("attention.sliding_window", context)
    width = model.get("attention.key_length", 0) + model.get("attention.value_length", 0)
    values = 0
    for layer, visits in enumerate(model.visits):
        if _per_layer(recurrent, layer):
            continue
        cells = min(context, window) if _per_layer(sliding, layer) else context
        values += visits * cells * _per_layer(heads, layer) * width
    return int(values * KV_BYTES[kv])


def place_experts(model: Model, budget: int, policy: str) -> Placement:
    """Choose which experts go in VRAM.

    loop-first:  layers that run most often first, one expert at a time.
    last-layers: whole layers from the end, which is what llama.cpp's --n-cpu-moe N leaves on the GPU.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}, use one of {POLICIES}")
    visits, sizes = model.visits, model.expert_layer_bytes
    if policy == "loop-first":
        order = sorted(sizes, key=lambda layer: (-visits[layer], layer))
    else:
        order = sorted(sizes, reverse=True)

    placed, used = dict.fromkeys(sizes, 0), 0
    for layer in order:
        each = sizes[layer] / model.n_expert
        count = min(model.n_expert, int((budget - used) / each))
        if policy == "last-layers" and count < model.n_expert:
            break
        placed[layer] = count
        used += math.ceil(count * each)
    reads = sum(visits[layer] for layer in sizes) * model.n_expert
    return Placement(placed, used, sum(visits[layer] * n for layer, n in placed.items()) / reads)


def plan_memory(
    model: Model, vram: int, context: int, kv: str, overhead: int, policy: str = "loop-first"
) -> MemoryPlan:
    """Split the model between VRAM and RAM. RAM holds the experts that are not in VRAM (llama.cpp's way)."""
    groups = model.group_bytes
    dense, cache = groups.get("dense", 0), kv_bytes(model, context, kv)
    free = vram - dense - cache - overhead
    placement = place_experts(model, max(0, free), policy)
    ram_experts = groups.get("experts", 0) - placement.bytes
    return MemoryPlan(
        fits=free >= 0,
        shortfall=max(0, -free),
        dense=dense,
        kv=cache,
        overhead=overhead,
        placement=placement,
        ram_experts=ram_experts,
        ram_used=ram_experts + groups.get("embedding", 0),
    )


def ram_speed_ceiling(model: Model, placement: Placement, bandwidth: float) -> float:
    """Most tokens per second that RAM bandwidth (bytes/s) allows. Real speed is lower."""
    visits, used = model.visits, model.n_expert_used / model.n_expert
    missed = sum(
        visits[layer] * size * used * (1 - placement.experts[layer] / model.n_expert)
        for layer, size in model.expert_layer_bytes.items()
    )
    return bandwidth / missed if missed > 0 else math.inf


def _per_layer(value, layer: int):
    return value[layer] if isinstance(value, list) else value
