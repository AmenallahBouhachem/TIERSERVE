"""Builds tiny GGUF files in memory so the reader can be tested without a model."""

import struct

from tierserve.gguf_meta import _parse

U32, F32, BOOL, STR, ARR, U64 = 4, 6, 7, 8, 9, 10
PACK = {U32: "I", F32: "f", BOOL: "?", U64: "Q"}


def _string(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(kind, value):
    if kind == STR:
        return _string(value)
    if isinstance(kind, tuple):  # (ARR, element kind)
        body = b"".join(_value(kind[1], v) for v in value)
        return struct.pack("<IQ", kind[1], len(value)) + body
    return struct.pack("<" + PACK[kind], value)


def build_gguf(metadata, tensors, align=32, with_data=True):
    """metadata: {key: (kind, value)}; tensors: [(name, dims, type, size in bytes)].

    Without data, returns the header and the size that the whole file would have.
    """
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, (kind, value) in metadata.items():
        tag = kind[0] if isinstance(kind, tuple) else kind
        out += _string(key) + struct.pack("<I", tag) + _value(kind, value)
    offset, data = 0, bytearray()
    for name, dims, ggml_type, size in tensors:
        out += _string(name) + struct.pack("<I", len(dims))
        out += b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", ggml_type, offset)
        padded = (size + align - 1) // align * align
        if with_data:
            data += bytes(padded)
        offset += padded
    out += b"\0" * (-len(out) % align)
    return bytes(out + data) if with_data else (out, len(out) + offset)


def big_model(expert_bytes):
    """The same model with any sizes, without writing a file."""
    header, size = looped_model(expert_bytes, with_data=False)
    return _parse("big.gguf", header, size)


def looped_model(expert_bytes=(640, 1280, 640), window=100, with_data=True):
    """Three layers, 4 experts each (2 used); the middle layer runs 3 times and layer 2 is global."""
    a = "toy."
    meta = {
        "general.architecture": (STR, "toy"),
        a + "block_count": (U32, 3),
        a + "expert_count": (U32, 4),
        a + "expert_used_count": (U32, 2),
        a + "attention.head_count_kv": ((ARR, U32), [8, 8, 8]),
        a + "attention.key_length": (U32, 16),
        a + "attention.value_length": (U32, 16),
        a + "attention.sliding_window": (U32, window),
        a + "attention.sliding_window_pattern": ((ARR, BOOL), [True, True, False]),
        a + "loop.start": (U32, 1),
        a + "loop.end": (U32, 2),
        a + "loop.count": (U32, 3),
        "tokenizer.ggml.tokens": ((ARR, STR), ["a", "bb", "ccc"]),
    }
    tensors = [("token_embd.weight", [8, 4], 30, 320), ("output.weight", [8, 4], 8, 64)]
    for i, size in enumerate(expert_bytes):
        tensors.append((f"blk.{i}.attn_q.weight", [8, 8], 8, 96))
        tensors.append((f"blk.{i}.ffn_down_exps.weight", [8, 2, 4], 22, size))
    return build_gguf(meta, tensors, with_data=with_data)
