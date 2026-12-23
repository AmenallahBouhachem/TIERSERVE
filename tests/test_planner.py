import pytest
from gguf_builder import big_model

from tierserve.calibrate import calibrate
from tierserve.costmodel import Speeds, seconds_per_token, work_per_token
from tierserve.planner import CannotRun, Machine, choose, ways

MIB = 2**20
SPEEDS = Speeds(cpu=1e4, gpu=1e6, pcie=2e4, ssd=1e3, pass_seconds=0.0, cached_pass_seconds=0.001)
CURVE = [(0.2, 0.6), (0.5, 0.9)]


@pytest.fixture
def model():
    return big_model((100 * MIB, 100 * MIB, 100 * MIB))


def machine(vram=400, ram=1000, overhead=50, speeds=SPEEDS, shares={0.0: 1.0}):
    return Machine(vram * MIB, ram * MIB, overhead * MIB, 10 * MIB, speeds, CURVE, shares)


def test_uses_only_the_gpu_when_everything_fits(model):
    plan = choose([model], machine(vram=400), context=10)
    assert plan.settings["cpu_layers"] == ()
    assert plan.ram < 20 * MIB
    assert "fits" in plan.reason


def test_picks_the_faster_way_when_it_does_not_fit(model):
    plan = choose([model], machine(vram=200), context=10)
    assert plan.vram <= 200 * MIB
    assert plan.settings.get("moe_cache_mib", 0) > 100 and len(plan.settings["cpu_layers"]) == 3
    slow_link = Speeds(1e4, 1e6, 1e2, 1e3, 0, 0.001)
    assert choose([model], machine(vram=200, speeds=slow_link), context=10).settings.get("moe_cache_mib", 0) == 0


def test_lets_the_cpu_share_the_misses_when_that_is_faster(model):
    def share(speeds):
        return choose([model], machine(vram=120, speeds=speeds, shares={0.0: 1.0, 0.5: 0.9}), context=10).settings["moe_cache_cpu_share"]

    assert share(Speeds(cpu=2e4, gpu=1e6, pcie=2e4, ssd=1e3, pass_seconds=0, cached_pass_seconds=0)) == 0.5
    assert share(Speeds(cpu=1e3, gpu=1e6, pcie=2e4, ssd=1e3, pass_seconds=0, cached_pass_seconds=0)) == 0.0


def test_can_combine_gpu_layers_with_a_cache_to_save_ram(model):
    # 300 MiB of experts, 260 MiB of RAM for them: one layer must leave RAM to avoid the SSD
    plan = choose([model], machine(vram=200, ram=260), context=10)
    assert plan.ssd_share == 0
    assert len(plan.settings["cpu_layers"]) == 2 and plan.settings["moe_cache_mib"] > 0
    assert plan.vram <= 200 * MIB


def test_every_way_is_available_for_checking_predictions(model):
    found = ways(model, machine(vram=200), context=10)
    assert len(found) == 3  # one layer on the GPU, with and without a cache, and a cache alone
    assert all(way.vram <= 200 * MIB for way in found)


def test_refuses_with_the_missing_amount_when_vram_is_too_small(model):
    with pytest.raises(CannotRun, match="0.02 GiB more GPU memory"):
        choose([model], machine(vram=30), context=10)


def test_warns_and_slows_down_when_ram_is_short(model):
    roomy = choose([model], machine(vram=120), context=10)
    short = choose([model], machine(vram=120, ram=200), context=10)
    assert short.tokens_per_second < roomy.tokens_per_second
    assert short.ssd_share > 0 and "SSD" in short.reason


def test_more_users_need_more_memory(model):
    one = choose([model], machine(vram=200), context=100_000)
    four = choose([model], machine(vram=200), context=100_000, users=4)
    assert four.kv == 4 * one.kv
    assert four.tokens_per_second < one.tokens_per_second


def test_quality_takes_the_larger_build_that_stays_in_memory(model):
    big = big_model((150 * MIB, 150 * MIB, 150 * MIB))
    assert choose([model, big], machine(vram=200), context=10, prefer="speed").model is model
    assert choose([model, big], machine(vram=200), context=10, prefer="quality").model is big
    assert choose([model, big], machine(vram=200, ram=350), context=10, prefer="quality").model is model


def result(name, model, cpu_layers=(0, 1, 2), cache=0, hits=None, holdout=False, share=0.0, **config):
    work = work_per_token(model, cpu_layers, hits, share)
    tps = 1 / seconds_per_token(work, SPEEDS)
    config = {"cpu_layers": cpu_layers, "moe_cache_mib": cache, "moe_cache_cpu_share": share, "threads": 6, "kv": "q8_0", "draft": None, "load_mode": "auto", **config}
    log = {"gpu_model_mib": 10, "gpu_kv_mib": 5, "gpu_state_mib": 0, "gpu_compute_mib": 20, "cache_hits": round(1e6 * (hits or 0)), "cache_misses": round(1e6 * (1 - hits)) if hits else 0}
    return {"name": name, "status": "ok", "holdout": holdout, "config": config, "engine_log": log, "memory": {"gpu_used_mib": 85 + cache}, "requests": [{"decode_tps": tps}]}


def test_calibration_predicts_held_back_runs_without_seeing_them(model):
    runs = [
        result("all RAM", model),
        result("layer 1", model, cpu_layers=(0, 2)),
        result("cache 60", model, cache=60, hits=0.6),
        result("cache 150", model, cache=150, hits=0.9),
        result("cache 60, CPU helps", model, cache=60, hits=0.54, share=0.5),
        result("held layers", model, cpu_layers=(1, 2), holdout=True),
        result("held cache", model, cache=105, hits=0.75, holdout=True),
        result("other threads", model, threads=12),
    ]
    found = calibrate(model, runs, gpu_speed=SPEEDS.gpu, ssd_speed=SPEEDS.ssd)
    assert [r["name"] for r in found["fit"]] == ["all RAM", "layer 1", "cache 60", "cache 150", "cache 60, CPU helps"]
    assert [r["name"] for r in found["holdout"]] == ["held layers", "held cache"]
    assert all(abs(r["error"]) < 0.01 for r in found["holdout"])
    assert found["gpu_overhead_mib"] == 70
    assert found["cpu_shares"] == {"0.0": 1.0, "0.5": pytest.approx(0.9)}  # how much of the hit rate is left
    assert found["hit_curve"] == [[pytest.approx(0.2), pytest.approx(0.6)], [pytest.approx(0.5), pytest.approx(0.9)]]


def test_calibration_needs_enough_runs(model):
    with pytest.raises(ValueError, match="at least"):
        calibrate(model, [result("one", model)], gpu_speed=1e6, ssd_speed=1e3)
