"""How unevenly a model uses its experts, from llama.cpp's routing trace (LLAMA_MOE_CACHE_TRACE).

The file format is documented by scripts/moe-cache-tune.py in the llama.cpp repository (MIT).
"""

import struct
from collections import Counter, OrderedDict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

MAX_GENERATION_BATCH = 8  # larger batches are prompt reading


@dataclass(frozen=True)
class Trace:
    n_expert: int
    n_used: int
    layers: list[int]
    reads: list[tuple[int, int]]  # (layer, expert), in order, while generating


def read_trace(path) -> Trace:
    data = Path(path).read_bytes()
    if data[:4] != b"MCT1":
        raise ValueError(f"{path} is not a llama.cpp expert-cache trace")
    pos = 4

    def take(fmt):
        nonlocal pos
        values = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return values

    _n_layer, n_used, n_groups = take("3I")
    layers, n_expert = [], 0
    for _ in range(n_groups):
        _, n_expert, count = take("3I")
        layers += take(f"{count}I")
        take("2d3Q")  # how the cache is divided between GPUs
        take(f"{take('I')[0]}Q")  # tensor sizes
    reads = []
    while pos < len(data):
        layer, used, count = take("3i")
        experts = take(f"{count}i")
        if count // used <= MAX_GENERATION_BATCH:
            reads += [(layer, expert) for expert in experts]
    return Trace(n_expert, n_used, sorted(layers), reads)


def top_share(trace: Trace, fraction: float) -> float:
    """Share of all reads that go to the most used `fraction` of the experts."""
    return sum(count for _, count in _top(trace, fraction)) / len(trace.reads)


def top_overlap(a: Trace, b: Trace, fraction: float) -> float:
    """How many of the most used experts two workloads have in common, from 0 to 1."""
    first, second = ({expert for expert, _ in _top(t, fraction)} for t in (a, b))
    return len(first & second) / max(len(first), 1)


def lru_hit_rate(trace: Trace, slots: int) -> float:
    """Hit rate of a cache that always drops the expert unused for longest."""
    cache, hits = OrderedDict(), 0
    for key in trace.reads:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        elif slots:
            if len(cache) >= slots:
                cache.popitem(last=False)
            cache[key] = None
    return hits / len(trace.reads)


def summarise(traces: dict[str, Trace]) -> dict:
    """The skew of each workload, and how much their most used experts overlap."""
    found = {}
    for name, trace in traces.items():
        total = len(trace.layers) * trace.n_expert
        found[name] = {
            "expert_reads": len(trace.reads),
            "experts_ever_used": len(set(trace.reads)) / total,
            "share_of_reads_by_top_experts": {f"{f:.0%}": top_share(trace, f) for f in (0.05, 0.1, 0.2, 0.3, 0.5)},
            "lru_hit_rate_by_cache_size": {f"{f:.0%}": lru_hit_rate(trace, round(f * total)) for f in (0.05, 0.1, 0.2, 0.3, 0.5)},
        }
    found["top_10%_in_common"] = {f"{a}, {b}": top_overlap(traces[a], traces[b], 0.1) for a, b in combinations(traces, 2)}
    return found


def _top(trace: Trace, fraction: float):
    return Counter(trace.reads).most_common(round(fraction * len(trace.layers) * trace.n_expert))
