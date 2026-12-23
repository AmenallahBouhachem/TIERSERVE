"""Command line: tierserve inspect | memory | profile | bench | report"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

from tierserve.costmodel import KV_BYTES, POLICIES, expert_bytes_per_token, plan_memory, ram_speed_ceiling
from tierserve.engines.base import EngineError
from tierserve.gguf_meta import GGUFError, read_model

GB, GIB = 1e9, 2**30


def inspect(args) -> None:
    model = read_model(args.model)
    visits = model.visits
    print(f"{args.model}\n  architecture {model.arch}, file {model.file_bytes / GB:.2f} GB, read {model.header_bytes / 1e6:.1f} MB")
    for name, size in sorted(model.group_bytes.items(), key=lambda item: -item[1]):
        print(f"  {name:10s}{size / GB:8.3f} GB")
    print(f"  {model.n_layers} layers, {sum(visits)} passes per token, {model.n_expert} experts per layer, {model.n_expert_used} used")
    if model.n_expert:
        print(f"  expert reads per token: {sum(visits) * model.n_expert_used}, {expert_bytes_per_token(model) / 1e6:.1f} MB")


def memory(args) -> None:
    model = read_model(args.model)
    print(f"{args.model}\n  context {args.context}, KV {args.kv}, working memory {args.overhead} GiB (assumed), RAM {args.ram_bandwidth} GB/s (assumed)")
    print(f"  {'VRAM':>7} {'policy':12} {'dense':>6} {'KV':>6} {'experts':>8} {'in RAM':>7} {'reads from VRAM':>16} {'RAM limit':>10}")
    for size in args.vram:
        for policy in POLICIES:
            plan = plan_memory(model, int(size * GIB), args.context, args.kv, int(args.overhead * GIB), policy)
            if not plan.fits:
                print(f"  {size:4g}GiB does not fit: {plan.shortfall / GIB:.2f} GiB short before any expert is placed")
                break
            limit = ram_speed_ceiling(model, plan.placement, args.ram_bandwidth * GB)
            shown = "none" if math.isinf(limit) else f"{limit:.0f} tok/s"
            print(
                f"  {size:4g}GiB {policy:12} {plan.dense / GIB:6.2f} {plan.kv / GIB:6.2f} {plan.placement.bytes / GIB:8.2f}"
                f" {plan.ram_used / GIB:7.2f} {plan.placement.hit_share:16.0%} {shown:>10}"
            )


def show_profile(args) -> None:
    from tierserve.hardware import profile

    print(json.dumps(profile(args.ssd_file), indent=1))


def bench(args) -> None:
    from tierserve.bench.runner import load_suite, run_suite
    from tierserve.engines.llamacpp import LlamaCpp

    data = Path(os.environ["TIERSERVE_DATA"])
    engine = LlamaCpp(args.engine or _newest(data / "engines", "llama-*"), *sorted((data / "engines").glob("cudart-*")))
    run_suite(load_suite(args.suite), engine, args.results, data / "logs", args.retry_failed, say=lambda text: print(text, flush=True))
    report(args)


def report(args) -> None:
    from tierserve.bench.report import table

    print(table(args.results))


def _newest(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not found:
        raise EngineError(f"no engine matching {pattern} in {folder}")
    return found[-1]


def main(argv=None) -> int:
    os.environ.setdefault("TIERSERVE_DATA", str(Path.home() / "tierserve-data"))
    parser = argparse.ArgumentParser(prog="tierserve", description=__doc__)
    commands = parser.add_subparsers(required=True)
    model_help = "local path, URL, or hf:org/repo/file.gguf"

    p = commands.add_parser("inspect", help="show what is in a model file without downloading it")
    p.add_argument("model", help=model_help)
    p.set_defaults(run=inspect)

    p = commands.add_parser("memory", help="show how a model splits between VRAM and RAM")
    p.add_argument("model", help=model_help)
    p.add_argument("--vram", type=float, nargs="+", default=[4, 6, 8, 10, 12], help="GiB")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--kv", choices=KV_BYTES, default="fp8")
    p.add_argument("--overhead", type=float, default=1.5, help="GiB of VRAM for the engine's own buffers")
    p.add_argument("--ram-bandwidth", type=float, default=40, help="GB/s")
    p.set_defaults(run=memory)

    p = commands.add_parser("profile", help="measure this PC")
    p.add_argument("--ssd-file", help="a large file on the SSD to test, for example a model")
    p.set_defaults(run=show_profile)

    p = commands.add_parser("bench", help="run a benchmark suite; finished runs are skipped")
    p.add_argument("suite", help="a TOML file, see benchmarks/")
    p.add_argument("--results", default="results/raw")
    p.add_argument("--engine", help="llama.cpp folder (default: the newest in $TIERSERVE_DATA/engines)")
    p.add_argument("--retry-failed", action="store_true")
    p.set_defaults(run=bench)

    p = commands.add_parser("report", help="print the results table")
    p.add_argument("--results", default="results/raw")
    p.set_defaults(run=report)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (GGUFError, EngineError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
