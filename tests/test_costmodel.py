import pytest
from gguf_builder import looped_model

from tierserve.costmodel import (
    expert_bytes_per_token,
    kv_bytes,
    place_experts,
    plan_memory,
    ram_speed_ceiling,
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
