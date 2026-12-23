"""Phase 0 gate: sizes from real headers match the model cards to within 1%."""

import pytest

from tierserve.costmodel import expert_bytes_per_token, kv_bytes
from tierserve.gguf_meta import read_model

pytestmark = pytest.mark.network
INKLING = "hf:ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-{}.gguf"
QWEN4 = "hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"


@pytest.mark.parametrize(
    "build, on_gpu, total", [("IQ2_S", 8.05, 8.98), ("Q2_K_XL", 8.86, 9.79), ("IQ3_XXS", 9.68, 10.61), ("IQ3_S", 10.50, 11.43)]
)
def test_inkling_sizes_match_the_card(build, on_gpu, total):
    model = read_model(INKLING.format(build))
    groups = model.group_bytes
    assert (groups["dense"] + groups["experts"]) / 1e9 == pytest.approx(on_gpu, rel=0.01)
    assert groups["embedding"] / 1e9 == pytest.approx(0.93, rel=0.01)
    assert model.file_bytes / 1e9 == pytest.approx(total, rel=0.01)
    assert sum(model.visits) == 48
    # Strata's figure: 32 KiB per token in fp16 over the 8 global passes, once the windows are full
    assert kv_bytes(model, 4096, "fp16") - kv_bytes(model, 4095, "fp16") == 32 * 1024


def test_qwen4_still_reads_correctly():
    model = read_model(QWEN4)
    groups = model.group_bytes
    assert (groups["dense"] + groups["experts"]) / 1e9 == pytest.approx(14.03, rel=0.01)
    assert expert_bytes_per_token(model) / 1e6 == pytest.approx(378.4, rel=0.001)
    assert kv_bytes(model, 2, "fp16") - kv_bytes(model, 1, "fp16") == 20480
