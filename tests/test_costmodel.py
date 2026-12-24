from dataclasses import replace

import pytest
from gguf_builder import looped_model

from tierserve.costmodel import (
    Speeds,
    Work,
    dense_bytes_per_token,
    expert_bytes_per_token,
    fit_speeds,
    hit_rate,
    kv_bytes,
    place_experts,
    plan_memory,
    ram_speed_ceiling,
    seconds_per_token,
    work_per_token,
)
from tierserve.gguf_meta import read_model


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(looped_model())
    return read_model(str(path))


def test_bytes_per_token_counts_every_visit(model):
    # 2 of 4 experts: half of each layer, and layer 1 is read three times
    assert expert_bytes_per_token(model) == (640 + 3 * 1280 + 640) / 2


def test_kv_grows_only_for_global_layers(model):
    per_visit = 8 * (16 + 16) * 2  # heads x (key + value) x fp16
    assert kv_bytes(model, 100, "fp16") == 5 * 100 * per_visit
    assert kv_bytes(model, 1000, "fp16") == (4 * 100 + 1000) * per_visit
    assert kv_bytes(model, 1000, "fp8") == kv_bytes(model, 1000, "fp16") / 2


def test_loop_first_fills_the_most_visited_layer(model):
    placed = place_experts(model, 1280, "loop-first")
    assert placed.experts == {0: 0, 1: 4, 2: 0}
    assert placed.hit_share == 3 / 5


def test_loop_first_places_single_experts_with_what_is_left(model):
    placed = place_experts(model, 1280 + 160, "loop-first")
    assert placed.experts == {0: 1, 1: 4, 2: 0}
    assert placed.bytes == 1440


def test_last_layers_policy_moves_whole_layers_only(model):
    placed = place_experts(model, 1280, "last-layers")
    assert placed.experts == {0: 0, 1: 0, 2: 4}
    assert placed.hit_share == 1 / 5


def test_unknown_policy_is_refused(model):
    with pytest.raises(ValueError, match="policy"):
        place_experts(model, 1, "random")


def test_plan_adds_up_and_never_exceeds_the_budget(model):
    plan = plan_memory(model, vram=6000, context=1, kv="fp16", overhead=1000)
    assert plan.fits
    assert plan.vram_used <= 6000
    assert plan.ram_experts == 2560 - plan.placement.bytes
    assert plan.ram_used == plan.ram_experts + 320


def test_plan_says_what_is_missing_when_it_cannot_fit(model):
    plan = plan_memory(model, vram=100, context=1, kv="fp16", overhead=1000)
    assert not plan.fits
    assert plan.shortfall > 0
    assert plan.placement.bytes == 0


def test_speed_ceiling_uses_the_real_size_of_the_missed_experts(model):
    def ceiling(budget):
        return ram_speed_ceiling(model, place_experts(model, budget, "loop-first"), bandwidth=2560)

    assert ceiling(0) == 1.0  # all 2560 bytes per token come from RAM
    assert ceiling(1280) == 4.0  # only layers 0 and 2 are left: 640 bytes, not 2/5 of 2560
    assert ceiling(2560) == float("inf")


# --- speed ---------------------------------------------------------------

SPEEDS = Speeds(cpu=1000, gpu=10_000, pcie=5000, ssd=500, overlap=0.5)


def test_work_splits_expert_reads_between_cpu_and_gpu(model):
    # layer 1 (3 passes, 1280 bytes, half its experts used) is on the GPU
    work = work_per_token(model, cpu_layers=(0, 2))
    assert (work.cpu, work.upload) == (640, 0)
    assert (work.gpu_alone, work.gpu_shared) == (1920 + dense_bytes_per_token(model), 0)


def test_dense_weights_are_read_on_every_pass(model):
    assert dense_bytes_per_token(model) == 64 + 5 * 96


def test_cache_misses_are_uploaded_or_left_to_the_cpu(model):
    work = work_per_token(model, cpu_layers=(0, 1, 2), hit_rate=0.75, cpu_share=0.5)
    assert work.upload == work.cpu == 0.125 * 2560
    assert (work.gpu_alone, work.gpu_shared) == (dense_bytes_per_token(model), 0.875 * 2560)


def test_without_enough_ram_every_cache_miss_is_read_from_the_ssd(model):
    assert work_per_token(model, (0, 1, 2), hit_rate=0.75).ssd == 0
    assert work_per_token(model, (0, 1, 2), fits_in_ram=False).ssd == 2560
    assert work_per_token(model, (0, 1, 2), hit_rate=0.75, fits_in_ram=False).ssd == pytest.approx(0.25 * 2560)


def test_seconds_per_token_adds_every_part():
    work = Work(cpu=100, gpu_alone=1000, gpu_shared=0, upload=0, ssd=50)
    assert seconds_per_token(work, SPEEDS) == pytest.approx(0.1 + 0.1 + 0.1)


def test_cpu_and_gpu_partly_work_at_the_same_time_on_a_cached_layer():
    def seconds(cpu, overlap):
        return seconds_per_token(Work(cpu, gpu_alone=0, gpu_shared=1000, upload=500, ssd=0), replace(SPEEDS, overlap=overlap))

    # upload and GPU take 0.2 s
    assert seconds(100, overlap=1) == pytest.approx(0.2)
    assert seconds(300, overlap=1) == pytest.approx(0.3)
    assert seconds(100, overlap=0) == pytest.approx(0.3)
    assert seconds(100, overlap=0.5) == pytest.approx(0.25)


@pytest.mark.parametrize("overlap", [0, 0.5, 1])
def test_fit_recovers_known_speeds(model, overlap):
    speeds = replace(SPEEDS, overlap=overlap)
    works = [work_per_token(model, layers) for layers in [(0, 1, 2), (0, 2), (1,)]]
    works += [work_per_token(model, (0, 1, 2), hit_rate=h) for h in (0.3, 0.6, 0.9)]
    works += [work_per_token(model, (0, 1, 2), hit_rate=0.5, cpu_share=share) for share in (0.2, 0.5, 0.95)]
    found = fit_speeds([(w, seconds_per_token(w, speeds)) for w in works], ssd=speeds.ssd)
    assert found.overlap == overlap
    assert (found.cpu, found.gpu, found.pcie) == pytest.approx((speeds.cpu, speeds.gpu, speeds.pcie))


def test_fit_never_returns_a_negative_time(model):
    works = [work_per_token(model, layers) for layers in [(0, 1, 2), (0, 2), (1,), (0,)]]
    # times that would need a GPU with a negative cost
    found = fit_speeds([(w, w.cpu / 1000 - w.gpu_alone / 1e5) for w in works], ssd=1)
    assert found.cpu > 0 and found.gpu > 0


def test_hit_curve_passes_through_its_points_and_never_falls():
    curve = [(0.3, 0.8), (0.1, 0.5)]
    assert hit_rate(curve, 0) == 0 and hit_rate(curve, 1) == 1
    assert hit_rate(curve, 0.1) == pytest.approx(0.5)
    # the first experts cached are the most useful: a quarter of the cache gives half of the hits
    assert hit_rate(curve, 0.025) == pytest.approx(0.25)
    noisy = [(0.1, 0.5), (0.11, 0.49), (0.3, 0.8)]
    assert hit_rate(noisy, 0.11) == pytest.approx(0.5)
