"""A stand-in engine with set speeds and failures, so the tools can be tested without a model.

python -m tierserve.engines.fake --port 9000 --tps 200 --crash-after 3
"""

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--load-time", type=float, default=0)
    parser.add_argument("--prompt-tps", type=float, default=5000)
    parser.add_argument("--tps", type=float, default=500)
    parser.add_argument("--reply", default="tok")
    parser.add_argument("--fail-load", action="store_true")
    parser.add_argument("--crash-after", type=int, help="exit in the middle of an answer, after this many tokens")
    args = parser.parse_args()

    if trace := os.environ.get("LLAMA_MOE_CACHE_TRACE"):
        with open(trace, "wb") as f:
            f.write(b"MCT1")
    if args.fail_load:
        sys.exit("error: out of memory while loading the model")
    ready_at = time.monotonic() + args.load_time
    busy = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "not found"})
            loading = time.monotonic() < ready_at
            self.reply(503 if loading else 200, {"status": "loading" if loading else "ok"})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = sum(len(m["content"].split()) for m in request["messages"])
            n = request.get("max_tokens", 16)
            with busy:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(prompt / args.prompt_tps)
                for i in range(n):
                    if i == args.crash_after:
                        os._exit(3)
                    time.sleep(1 / args.tps)
                    self.event({"choices": [{"delta": {"content": args.reply + " "}, "finish_reason": None}]})
                timings = {
                    "prompt_n": prompt,
                    "prompt_ms": 1000 * prompt / args.prompt_tps,
                    "prompt_per_second": args.prompt_tps,
                    "predicted_n": n,
                    "predicted_ms": 1000 * n / args.tps,
                    "predicted_per_second": args.tps,
                }
                self.event({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": timings})
                self.wfile.write(b"data: [DONE]\n\n")

        def event(self, body):
            self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
            self.wfile.flush()

        def reply(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
