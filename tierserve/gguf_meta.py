"""Read a GGUF file's header (local or over HTTP) and say where its bytes belong.

Only the header is read, about 10 to 20 MB, so a model can be examined before it is downloaded.
"""

import hashlib
import re
import struct
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

CHUNK = 4 << 20
MAX_HEADER = 256 << 20
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


class GGUFError(Exception):
    """The file cannot be read as a GGUF header."""


class _NeedMore(Exception):
    """The bytes read so far end in the middle of the header."""


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple[int, ...]
    type: int
    nbytes: int  # includes up to 31 bytes of alignment padding


@dataclass(frozen=True)
class Model:
    source: str
    file_bytes: int
    header_bytes: int
    arch: str
    metadata: dict = field(repr=False)
    tensors: list[Tensor] = field(repr=False)

    def get(self, key, default=None):
        return self.metadata.get(f"{self.arch}.{key}", default)

    @property
    def n_layers(self) -> int:
        """Layers of the main model; a built-in draft layer is not counted."""
        return self.get("block_count", 0) - self.get("nextn_predict_layers", 0)

    @property
    def n_expert(self) -> int:
        return self.get("expert_count", 0)

    @property
    def n_expert_used(self) -> int:
        return self.get("expert_used_count", 0)

    @property
    def visits(self) -> list[int]:
        """How many times each layer runs per token. Looped models run some layers more than once."""
        start, end = self.get("loop.start", 0), self.get("loop.end", 0)
        count = self.get("loop.count", 1)
        return [count if start <= i < end else 1 for i in range(self.n_layers)]

    @property
    def group_bytes(self) -> dict[str, int]:
        """Bytes per group: embedding, ngram, dense, experts, draft."""
        total = Counter()
        for t in self.tensors:
            total[self._group(t.name)] += t.nbytes
        return dict(total)

    @property
    def expert_layer_bytes(self) -> dict[int, int]:
        """Bytes of all routed experts, per layer."""
        total = Counter()
        for t in self.tensors:
            if self._group(t.name) == "experts":
                total[_layer(t.name)] += t.nbytes
        return dict(sorted(total.items()))

    @property
    def dense_layer_bytes(self) -> dict[int | None, int]:
        """Bytes of the other GPU weights, per layer; None holds those outside the layers, such as the output head."""
        total = Counter()
        for t in self.tensors:
            if self._group(t.name) == "dense":
                total[_layer(t.name)] += t.nbytes
        return dict(total)

    def _group(self, name: str) -> str:
        layer = _layer(name)
        if layer is not None and layer >= self.n_layers:
            return "draft"
        if name.startswith("token_embd"):
            return "embedding"
        if name.startswith("per_layer_token_embd"):
            return "ngram"
        return "experts" if "_exps." in name else "dense"


def _layer(name: str) -> int | None:
    match = re.match(r"blk\.(\d+)\.", name)
    return int(match[1]) if match else None


def hf_url(source: str) -> str:
    """Turn hf:org/repo/path/file.gguf into a download URL; leave anything else unchanged."""
    if not source.startswith("hf:"):
        return source
    org, repo, path = source[3:].split("/", 2)
    return f"https://huggingface.co/{org}/{repo}/resolve/main/{path}"


def read_model(source: str, chunk: int = CHUNK, cache_dir=None) -> Model:
    """With cache_dir, the header of a remote file is kept there and downloaded only once."""
    url = hf_url(source)
    if cache_dir and url.startswith("http"):
        saved = Path(cache_dir) / f"{hashlib.sha256(url.encode()).hexdigest()[:24]}.header"
        if saved.exists():
            data = saved.read_bytes()
            return _parse(source, data[8:], int.from_bytes(data[:8], "little"))
    fetch = _fetch_http if url.startswith(("http://", "https://")) else _fetch_file
    data, total = fetch(url, 0, chunk)
    while True:
        try:
            model = _parse(source, data, total)
            if cache_dir and url.startswith("http"):
                saved.parent.mkdir(parents=True, exist_ok=True)
                saved.write_bytes(total.to_bytes(8, "little") + data[: model.header_bytes])
            return model
        except _NeedMore:
            if len(data) >= total:
                raise GGUFError(f"{source}: the file ends inside its header") from None
            if len(data) >= MAX_HEADER:
                raise GGUFError(f"{source}: the header is larger than {MAX_HEADER >> 20} MB") from None
        more, _ = fetch(url, len(data), max(chunk, len(data)))
        data += more


def _fetch_file(path: str, start: int, size: int) -> tuple[bytes, int]:
    try:
        with open(path, "rb") as f:
            total = f.seek(0, 2)
            f.seek(start)
            return f.read(size), total
    except OSError as e:
        raise GGUFError(f"{path}: {e.strerror}") from e


def _fetch_http(url: str, start: int, size: int) -> tuple[bytes, int]:
    headers = {"Range": f"bytes={start}-{start + size - 1}", "User-Agent": "tierserve"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
            if r.status != 206 or not total.isdigit():
                raise GGUFError(f"{url}: the server does not support range requests")
            return r.read(size), int(total)
    except urllib.error.HTTPError as e:
        raise GGUFError(f"{url}: HTTP {e.code}") from e
    except OSError as e:
        raise GGUFError(f"{url}: {e}") from e


class _Cursor:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def skip(self, n: int) -> int:
        start = self.pos
        if start + n > len(self.data):
            raise _NeedMore
        self.pos += n
        return start

    def unpack(self, fmt: str):
        values = struct.unpack_from("<" + fmt, self.data, self.skip(struct.calcsize("<" + fmt)))
        return values[0] if len(values) == 1 else values

    def string(self) -> str:
        n = self.unpack("Q")
        start = self.skip(n)
        return self.data[start : start + n].decode("utf-8", "replace")

    def value(self, kind: int):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            item, n = self.unpack("IQ")
            if item == STRING:
                return [self.string() for _ in range(n)]
            if item not in SCALARS:
                raise GGUFError(f"unknown metadata type {item}")
            values = self.unpack(f"{n}{SCALARS[item]}") if n else ()
            return [values] if n == 1 else list(values)
        if kind not in SCALARS:
            raise GGUFError(f"unknown metadata type {kind}")
        return self.unpack(SCALARS[kind])


def _parse(source: str, data: bytes, total: int) -> Model:
    if data[:4] != b"GGUF":
        raise GGUFError(f"{source}: not a GGUF file")
    cur = _Cursor(data)
    cur.skip(4)
    _version, n_tensors, n_metadata = cur.unpack("IQQ")
    metadata = {}
    for _ in range(n_metadata):
        key = cur.string()
        metadata[key] = cur.value(cur.unpack("I"))
    infos = []
    for _ in range(n_tensors):
        name = cur.string()
        dims = tuple(cur.unpack("Q") for _ in range(cur.unpack("I")))
        kind, offset = cur.unpack("IQ")
        infos.append((offset, name, dims, kind))

    align = metadata.get("general.alignment", 32)
    data_start = (cur.pos + align - 1) // align * align
    infos.sort()
    ends = [info[0] for info in infos[1:]] + [total - data_start]
    tensors = [Tensor(name, dims, kind, end - offset) for (offset, name, dims, kind), end in zip(infos, ends)]
    return Model(source, total, cur.pos, metadata.get("general.architecture", ""), metadata, tensors)
