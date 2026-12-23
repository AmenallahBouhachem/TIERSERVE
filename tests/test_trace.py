import struct

import pytest

from tierserve.trace import Trace, lru_hit_rate, read_trace, summarise, top_overlap, top_share


def trace_bytes(records, n_expert=4, layers=(0, 1), used=2):
    out = b"MCT1" + struct.pack("<3I", len(layers), used, 1)
    out += struct.pack("<3I", 0, n_expert, len(layers)) + struct.pack(f"<{len(layers)}I", *layers)
    out += struct.pack("<2d", 1, 1) + struct.pack("<3Q", 1000, 1000, 128) + struct.pack("<I", 1) + struct.pack("<Q", 100)
    for layer, ids in records:
        out += struct.pack(f"<3i{len(ids)}i", layer, used, len(ids), *ids)
    return out


def test_reads_llama_cpp_traces(tmp_path):
    path = tmp_path / "t.trace"
    path.write_bytes(trace_bytes([(0, [1, 2]), (1, [0, 3])]))
    trace = read_trace(path)
    assert (trace.n_expert, trace.n_used, trace.layers) == (4, 2, [0, 1])
    assert trace.reads == [(0, 1), (0, 2), (1, 0), (1, 3)]


def test_prompt_batches_are_left_out(tmp_path):
    path = tmp_path / "t.trace"
    path.write_bytes(trace_bytes([(0, [1, 2] * 40), (0, [1, 2])]))
    assert len(read_trace(path).reads) == 2  # only the single-token step is generation


def test_other_files_are_refused(tmp_path):
    path = tmp_path / "t.trace"
    path.write_bytes(b"nope")
    with pytest.raises(ValueError, match="trace"):
        read_trace(path)


def test_top_share_measures_skew():
    even = Trace(4, 2, [0], [(0, e) for e in (0, 1, 2, 3)])
    skewed = Trace(4, 2, [0], [(0, 0)] * 9 + [(0, 1)])
    assert top_share(even, 0.25) == 0.25
    assert top_share(skewed, 0.25) == 0.9


def test_lru_keeps_what_was_used_recently():
    trace = Trace(4, 1, [0], [(0, e) for e in (0, 1, 0, 1, 2, 0)])
    assert lru_hit_rate(trace, 2) == pytest.approx(2 / 6)  # 2 pushes out 0, so the last read misses
    assert lru_hit_rate(trace, 4) == pytest.approx(3 / 6)
    assert lru_hit_rate(trace, 0) == 0


def test_overlap_of_popular_experts():
    a = Trace(4, 1, [0], [(0, 0)] * 5 + [(0, 1)] * 4 + [(0, 2)])
    b = Trace(4, 1, [0], [(0, 0)] * 5 + [(0, 3)] * 4 + [(0, 2)])
    assert top_overlap(a, b, 0.5) == 0.5


def test_summary_compares_workloads():
    chat = Trace(10, 1, [0], [(0, 0)] * 9 + [(0, 1)])
    code = Trace(10, 1, [0], [(0, 5)] * 9 + [(0, 1)])
    found = summarise({"chat": chat, "code": code})
    assert found["chat"]["share_of_reads_by_top_experts"]["10%"] == 0.9
    assert found["top_10%_in_common"] == {"chat, code": 0.0}
