import http.server
import threading

import pytest
from gguf_builder import STR, U32, build_gguf, looped_model

from tierserve.gguf_meta import GGUFError, hf_url, read_model


@pytest.fixture
def serve():
    """Serves bytes over HTTP and records how many were sent."""
    servers = []

    def start(blob, ranges=True):
        sent = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                lo, hi = 0, len(blob) - 1
                if ranges and "Range" in self.headers:
                    a, b = self.headers["Range"].removeprefix("bytes=").split("-")
                    lo, hi = int(a), min(int(b), len(blob) - 1)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(blob)}")
                else:
                    self.send_response(200)
                body = blob[lo : hi + 1]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                    sent.append(len(body))
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/m.gguf", sent

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_groups_tensors_by_where_they_live(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(looped_model())
    model = read_model(str(path))
    assert model.group_bytes == {"embedding": 320, "dense": 64 + 3 * 96, "experts": 640 + 1280 + 640}
    assert model.expert_layer_bytes == {0: 640, 1: 1280, 2: 640}
    assert (model.n_expert, model.n_expert_used) == (4, 2)


def test_looped_layers_are_counted_once_per_visit(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(looped_model())
    assert read_model(str(path)).visits == [1, 3, 1]


def test_draft_block_and_ngram_table_are_separate(tmp_path):
    blob = build_gguf(
        {
            "general.architecture": (STR, "toy"),
            "toy.block_count": (U32, 2),
            "toy.nextn_predict_layers": (U32, 1),
            "toy.expert_count": (U32, 4),
            "toy.expert_used_count": (U32, 2),
        },
        [
            ("per_layer_token_embd.weight", [4, 4], 8, 4096),
            ("blk.0.ffn_up_exps.weight", [4, 4, 4], 22, 640),
            ("blk.1.ffn_up_exps.weight", [4, 4, 4], 22, 320),
        ],
    )
    path = tmp_path / "m.gguf"
    path.write_bytes(blob)
    model = read_model(str(path))
    assert model.group_bytes == {"ngram": 4096, "experts": 640, "draft": 320}
    assert model.visits == [1]


def test_remote_read_matches_local_and_stops_after_the_header(serve, tmp_path):
    blob = looped_model(expert_bytes=(400_000, 400_000, 400_000))
    path = tmp_path / "m.gguf"
    path.write_bytes(blob)
    url, sent = serve(blob)
    remote = read_model(url, chunk=512)
    assert remote.group_bytes == read_model(str(path)).group_bytes
    assert sum(sent) < 10_000


def test_a_remote_header_is_downloaded_only_once(serve, tmp_path):
    url, sent = serve(looped_model())
    first = read_model(url, cache_dir=tmp_path)
    downloaded = len(sent)
    assert read_model(url, cache_dir=tmp_path).group_bytes == first.group_bytes
    assert len(sent) == downloaded


def test_refuses_a_server_that_would_send_the_whole_file(serve):
    url, _ = serve(looped_model(), ranges=False)
    with pytest.raises(GGUFError, match="range"):
        read_model(url)


@pytest.mark.parametrize("blob", [b"", b"<html>not a model</html>", looped_model()[:200]])
def test_bad_files_give_a_clear_error(tmp_path, blob):
    path = tmp_path / "m.gguf"
    path.write_bytes(blob)
    with pytest.raises(GGUFError):
        read_model(str(path))


def test_hf_shorthand():
    assert hf_url("hf:org/repo/sub/x.gguf") == "https://huggingface.co/org/repo/resolve/main/sub/x.gguf"
