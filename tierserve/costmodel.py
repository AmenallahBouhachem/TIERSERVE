"""Predict memory use, and the speed limit set by RAM. Pure functions: sizes in bytes, no I/O."""

import math
from dataclasses import dataclass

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
