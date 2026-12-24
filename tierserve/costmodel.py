"""Predict memory use and speed. Pure functions: sizes in bytes, times in seconds, no I/O."""

import math
from dataclasses import dataclass

import numpy as np

from tierserve.gguf_meta import Model

# Bytes per stored KV value. q8_0 and q4_0 are ggml blocks of 32 values plus a scale.
KV_BYTES = {"fp16": 2.0, "fp8": 1.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
POLICIES = ("loop-first", "last-layers")
OVERLAPS = (1.0, 0.75, 0.5, 0.25, 0.0)


@dataclass(frozen=True)
class Placement:
    experts: dict[int, int]  # layer -> number of its experts in VRAM
    bytes: int
    hit_share: float  # share of expert reads served from VRAM if all experts of a layer are equally likely


@dataclass(frozen=True)
class Work:
    """Bytes that have to be handled for one token."""

    cpu: float  # experts computed by the CPU
    gpu_alone: float  # computed by the GPU while the CPU waits: other weights, and layers placed on the GPU
    gpu_shared: float  # experts computed by the GPU in cached layers, while the CPU can work too
    upload: float  # experts copied from RAM to the GPU
    ssd: float  # experts that have to be read from the SSD first


@dataclass(frozen=True)
class Speeds:
    """What this PC can do, in bytes per second."""

    cpu: float
    gpu: float  # effective: it also covers small fixed costs, so it is lower than the card's memory speed
    pcie: float
    ssd: float
    overlap: float  # in cached layers, how much of the faster side's work is hidden behind the slower side (0 to 1)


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


def work_per_token(model: Model, cpu_layers, hit_rate=None, cpu_share=0.0, fits_in_ram=True) -> Work:
    """Work for one token.

    cpu_layers: layers whose experts live in RAM.
    hit_rate:   share of their reads found in the GPU expert cache; None means there is no cache.
    cpu_share:  share of the cache misses that the CPU computes; the others are uploaded.
    fits_in_ram: if not, count every read that misses the GPU cache as an SSD read. Layers are used in the same
                order for every token, so the system keeps dropping the experts that are needed next. Being 0.5 GB
                short is therefore nearly as slow as 1.5 GB (measured, see results/driver-621.47).
    """
    sizes, visits, used = model.expert_layer_bytes, model.visits, model.n_expert_used / model.n_expert
    reads = sum(visits[i] * sizes[i] for i in cpu_layers) * used
    missed = reads if hit_rate is None else (1 - hit_rate) * reads
    cpu = missed if hit_rate is None else missed * cpu_share
    return Work(
        cpu=cpu,
        gpu_alone=expert_bytes_per_token(model) - reads + dense_bytes_per_token(model),
        gpu_shared=reads - cpu,
        upload=missed - cpu,
        ssd=0.0 if fits_in_ram else missed,
    )


def seconds_per_token(work: Work, speeds: Speeds) -> float:
    sides = work.cpu / speeds.cpu, work.gpu_shared / speeds.gpu + work.upload / speeds.pcie
    return max(sides) + (1 - speeds.overlap) * min(sides) + work.gpu_alone / speeds.gpu + work.ssd / speeds.ssd


def fit_speeds(observations: list[tuple[Work, float]], ssd: float) -> Speeds:
    """Speeds that best explain (work, measured seconds per token), counting relative errors.

    Each overlap is judged on runs left out of the fit one by one, so a lucky fit does not win.
    """

    def left_out_error(overlap):
        total = 0.0
        for i, (work, seconds) in enumerate(observations):
            speeds = _fit(observations[:i] + observations[i + 1 :], ssd, overlap)
            total += abs(seconds / seconds_per_token(work, speeds) - 1)
        return round(total / len(observations), 6)

    return _fit(observations, ssd, min(OVERLAPS, key=left_out_error))


def _fit(observations, ssd, overlap) -> Speeds:
    """Least squares. Which side is slower depends on the result, so it is repeated until that settles."""
    cpu_is_slower = [not work.gpu_shared for work, _ in observations]
    for _ in range(20):
        speeds = _fit_linear(observations, cpu_is_slower, ssd, overlap)
        now = [w.cpu / speeds.cpu > w.gpu_shared / speeds.gpu + w.upload / speeds.pcie for w, _ in observations]
        if now == cpu_is_slower:
            break
        cpu_is_slower = now
    return speeds


def _fit_linear(observations, cpu_is_slower, ssd, overlap) -> Speeds:
    rows, times = [], []
    for (w, seconds), cpu_slower in zip(observations, cpu_is_slower):
        cpu_part, gpu_part = (1, 1 - overlap) if cpu_slower else (1 - overlap, 1)
        rows.append([w.cpu * cpu_part, w.gpu_alone + w.gpu_shared * gpu_part, w.upload * gpu_part])
        times.append(seconds - w.ssd / ssd)
    weight = 1 / np.array([seconds for _, seconds in observations])
    rows, times = np.array(rows, dtype=float) * weight[:, None], np.array(times) * weight
    scale = np.where(rows.max(axis=0) > 0, rows.max(axis=0), 1)
    active, solution = [0, 1, 2], np.zeros(3)
    while active:  # drop a part whose cost would come out negative, then fit again
        found = np.linalg.lstsq(rows[:, active] / scale[active], times, rcond=None)[0]
        if found.min() >= 0:
            solution[active] = found / scale[active]
            break
        active.pop(int(found.argmin()))
    cpu, gpu, pcie = (1 / float(cost) if cost else math.inf for cost in solution)
    return Speeds(cpu, gpu, pcie, ssd, overlap)


def hit_rate(curve: list[tuple[float, float]], share: float) -> float:
    """Share of the expert reads found in a cache that holds `share` of the experts, read off measured points.

    The most used experts are cached first, so the curve starts steeply. On a square-root scale it is nearly straight.
    """
    xs, ys = zip((0.0, 0.0), *sorted(map(tuple, curve)), (1.0, 1.0))
    return float(np.interp(math.sqrt(share), np.sqrt(xs), np.maximum.accumulate(ys)))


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
