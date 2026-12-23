"""Command line: tierserve inspect | memory"""

import argparse
import math
import sys

from tierserve.costmodel import KV_BYTES, POLICIES, expert_bytes_per_token, plan_memory, ram_speed_ceiling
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


def main(argv=None) -> int:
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

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except GGUFError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
