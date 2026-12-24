"""Learn this PC's speeds from benchmark results, and test them on runs that were held back."""

import statistics
from collections import Counter
from dataclasses import replace

from tierserve.costmodel import Work, fit_speeds, hit_rate, seconds_per_token, work_per_token
from tierserve.gguf_meta import Model

MIB = 2**20
MIN_RUNS = 5  # one more than the unknowns: CPU, GPU, PCIe and overlap


def calibrate(measured: list[tuple[Model, list[dict]]], ssd_speed: float) -> dict:
    """measured: each model with its runs. Several models together tell more than one."""
    measured = [(model, _comparable(runs)) for model, runs in measured]
    fit_runs = [(model, run) for model, runs in measured for run in runs if not run["holdout"]]
    if len(fit_runs) < MIN_RUNS:
        raise ValueError(f"calibration needs at least {MIN_RUNS} finished runs that are not held back, found {len(fit_runs)}")

    cached = [(model, run) for model, run in fit_runs if run["config"]["moe_cache_mib"]]
    curves = {}
    for model, run in cached:
        if not run["config"]["moe_cache_cpu_share"]:
            curves.setdefault(model.arch, []).append([_cache_share(model, run), _measured_hits(run)])
    # experts that the CPU computes are not added to the cache, so it finds fewer of them there later
    left = {0.0: [1.0]}
    for model, run in cached:
        if share := run["config"]["moe_cache_cpu_share"]:
            left.setdefault(float(share), []).append(_measured_hits(run) / hit_rate(curves[model.arch], _cache_share(model, run)))
    speeds = fit_speeds([(_work(model, run, _measured_hits(run)), _seconds(run)) for model, run in fit_runs], ssd_speed)

    def compare(model, run, hits):
        predicted, seen = 1 / seconds_per_token(_work(model, run, hits), speeds), 1 / _seconds(run)
        return {"model": model.arch, "name": run["name"], "predicted_tps": predicted, "measured_tps": seen, "error": predicted / seen - 1}

    return {
        "speeds": vars(speeds),
        "hit_curves": {arch: sorted(points) for arch, points in curves.items()},
        "cpu_shares": {str(share): statistics.median(values) for share, values in sorted(left.items())},
        "gpu_overhead_mib": {model.arch: statistics.median(map(_gpu_overhead, runs)) for model, runs in measured if runs},
        "fit": [compare(model, run, _measured_hits(run)) for model, run in fit_runs],
        # a real prediction does not know the hit rate, so it is read off the curve here
        "holdout": [
            compare(model, run, hit_rate(curves[model.arch], _cache_share(model, run)) if run["config"]["moe_cache_mib"] else None)
            for model, runs in measured
            for run in runs
            if run["holdout"]
        ],
    }


def _comparable(runs):
    """Finished runs that differ only in where the experts are."""

    def plain(run):
        config = run["config"]
        special = config["draft"] or {"--spec-type", "--moe-cache-fit"} & set(config["extra"])
        return not special and (config["kv"], config["load_mode"], config["parallel"]) == ("q8_0", "auto", 1)

    runs = [run for run in runs if run["status"] == "ok" and "trace_file" not in run and "holdout" in run and plain(run)]
    for key in ("threads", "context"):
        if runs:
            usual = Counter(run["config"][key] for run in runs).most_common(1)[0][0]
            runs = [run for run in runs if run["config"][key] == usual]
    return runs


def _work(model, run, hits) -> Work:
    work = work_per_token(model, run["config"]["cpu_layers"], hits, run["config"]["moe_cache_cpu_share"])
    return replace(work, ssd=run["disk_read_bytes"] / sum(request["output_tokens"] for request in run["requests"]))


def _seconds(run) -> float:
    return 1 / statistics.median(request["decode_tps"] for request in run["requests"])


def _measured_hits(run) -> float | None:
    log = run["engine_log"]
    reads = log["cache_hits"] + log["cache_misses"]
    return log["cache_hits"] / reads if reads else None


def _cache_share(model, run) -> float:
    """The cache only serves the layers whose experts are in RAM."""
    return run["config"]["moe_cache_mib"] * MIB / sum(model.expert_layer_bytes[layer] for layer in run["config"]["cpu_layers"])


def _gpu_overhead(run) -> float:
    """GPU memory beside the weights, the KV cache and the expert cache."""
    log = run["engine_log"]
    known = log["gpu_model_mib"] + log["gpu_kv_mib"] + log["gpu_state_mib"] + run["config"]["moe_cache_mib"]
    return run["memory"]["gpu_used_mib"] - known
