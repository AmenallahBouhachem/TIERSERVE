"""Learn this PC's speeds from benchmark results, and test them on runs that were held back."""

import statistics
from collections import Counter

from tierserve.costmodel import Work, fit_speeds, hit_rate, seconds_per_token, work_per_token
from tierserve.gguf_meta import Model

MIB = 2**20
MIN_RUNS = 4  # as many as there are unknowns


def calibrate(model: Model, runs: list[dict], gpu_speed: float, ssd_speed: float) -> dict:
    """gpu_speed is assumed (see costmodel.fit_speeds); everything else comes from the runs."""
    runs = _comparable(runs)
    fit_runs = [run for run in runs if not run["holdout"]]
    if len(fit_runs) < MIN_RUNS:
        raise ValueError(f"calibration needs at least {MIN_RUNS} finished runs that are not held back, found {len(fit_runs)}")
    cached = [run for run in fit_runs if run["config"]["moe_cache_mib"]]
    curve = sorted([_cache_share(model, run), _measured_hits(run)] for run in cached if not run["config"]["moe_cache_cpu_share"])
    # experts that the CPU computes are not added to the cache, so it finds fewer of them there later
    cpu_shares = {"0.0": 1.0}
    for run in cached:
        if share := run["config"]["moe_cache_cpu_share"]:
            cpu_shares[str(float(share))] = _measured_hits(run) / hit_rate(curve, _cache_share(model, run))
    speeds = fit_speeds([(_work(model, run, _measured_hits(run)), _seconds(run)) for run in fit_runs], gpu_speed, ssd_speed)

    def compare(run, hits):
        predicted, measured = 1 / seconds_per_token(_work(model, run, hits), speeds), 1 / _seconds(run)
        return {"name": run["name"], "predicted_tps": predicted, "measured_tps": measured, "error": predicted / measured - 1}

    return {
        "speeds": vars(speeds),
        "hit_curve": curve,
        "cpu_shares": cpu_shares,
        "gpu_overhead_mib": statistics.median(_gpu_overhead(run) for run in runs),
        "fit": [compare(run, _measured_hits(run)) for run in fit_runs],
        # a real prediction does not know the hit rate, so it is read off the curve here
        "holdout": [
            compare(run, hit_rate(curve, _cache_share(model, run)) if run["config"]["moe_cache_mib"] else None)
            for run in runs
            if run["holdout"]
        ],
    }


def _comparable(runs):
    """Finished runs that differ only in where the experts are."""
    runs = [
        run
        for run in runs
        if run["status"] == "ok"
        and "trace_file" not in run
        and "holdout" in run
        and (run["config"]["draft"], run["config"]["kv"], run["config"]["load_mode"]) == (None, "q8_0", "auto")
    ]
    if not runs:
        return runs
    threads = Counter(run["config"]["threads"] for run in runs).most_common(1)[0][0]
    return [run for run in runs if run["config"]["threads"] == threads]


def _work(model, run, hits) -> Work:
    return work_per_token(model, run["config"]["cpu_layers"], hits, run["config"]["moe_cache_cpu_share"])


def _seconds(run) -> float:
    return 1 / statistics.median(request["decode_tps"] for request in run["requests"])


def _measured_hits(run) -> float | None:
    log = run["engine_log"]
    reads = log["cache_hits"] + log["cache_misses"]
    return log["cache_hits"] / reads if reads else None


def _cache_share(model, run) -> float:
    return run["config"]["moe_cache_mib"] * MIB / model.group_bytes["experts"]


def _gpu_overhead(run) -> float:
    """GPU memory beside the weights, the KV cache and the expert cache."""
    log = run["engine_log"]
    known = log["gpu_model_mib"] + log["gpu_kv_mib"] + log["gpu_state_mib"] + run["config"]["moe_cache_mib"]
    return run["memory"]["gpu_used_mib"] - known
