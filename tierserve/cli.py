"""Command line: tierserve inspect | memory | profile | bench | report | experts | calibrate | plan | check | quality"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from tierserve.costmodel import KV_BYTES, POLICIES, expert_bytes_per_token, plan_memory, ram_speed_ceiling
from tierserve.engines.base import EngineError
from tierserve.gguf_meta import GGUFError, read_model
from tierserve.planner import CannotRun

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

    logs = Path(os.environ["TIERSERVE_DATA"]) / "logs"
    suite = load_suite(args.suite)
    run_suite(suite, _engine(args.engine, suite.engine), args.results, logs, args.retry_failed, say=lambda text: print(text, flush=True))
    report(args)


def quality(args) -> None:
    from tierserve.bench.runner import load_suite, run_quality

    suite = load_suite(args.suite)
    found = run_quality(suite, args.run_name, _engine(args.engine, suite.engine), args.questions, Path(os.environ["TIERSERVE_DATA"]) / "logs")
    Path(args.out).write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(f"{found['right']} of {found['questions']} right", {kind: f"{share:.0%}" for kind, share in found["by_kind"].items()})


def check(args) -> None:
    from tierserve.bench.report import load
    from tierserve.checks import check_prediction

    found = check_prediction(json.loads(Path(args.prediction).read_text(encoding="utf-8")), load(args.results))
    if not found:
        raise ValueError("none of the predicted configurations has been measured yet")
    for row in found:
        print(f"{'* ' if row['best'] else '  '}{row['name']:54} predicted {row['predicted_tps']:5.1f}  measured {row['measured_tps']:5.1f}  {row['error']:+.1%}")
    print("* the main prediction")
    if args.plot:
        from tierserve.bench.plots import prediction_chart

        Path(args.plot).write_text(prediction_chart(found, args.limit / 100), encoding="utf-8", newline="\n")


def _engine(folder, name):
    from tierserve.engines.llamacpp import LlamaCpp
    from tierserve.engines.strata import Strata

    if name == "strata":
        return Strata(folder or Path(os.environ["TIERSERVE_DATA"]) / "strata")
    engines = Path(os.environ["TIERSERVE_DATA"]) / "engines"
    return LlamaCpp(folder or _newest(engines, "llama-*"), *sorted(engines.glob("cudart-*")))


def report(args) -> None:
    from tierserve.bench.report import table

    print(table(args.results))


def experts(args) -> None:
    from tierserve.bench.report import load
    from tierserve.trace import read_trace, summarise

    runs = [run for run in load(args.results) if run["status"] == "ok" and "trace_file" in run]
    if not runs:
        raise ValueError("no finished trace runs; add trace = true to a run in a suite")
    found = summarise({"+".join(run["workload"]["kinds"]): read_trace(run["trace_file"]) for run in runs})
    Path(args.out).write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(json.dumps(found, indent=1))


def calibrate_speeds(args) -> None:
    from tierserve.bench.report import load
    from tierserve.calibrate import calibrate
    from tierserve.hardware import ssd_bandwidth

    paths, runs = [os.path.expandvars(model) for model in args.model], load(args.results)
    measured = [(read_model(path), [run for run in runs if Path(run["config"]["model"]).name == Path(path).name]) for path in paths]
    ssd = max(ssd_bandwidth(paths[0]) for _ in range(3))  # other programs can only make it look slower
    result = calibrate(measured, ssd)
    record = {"calibrated_on": [Path(path).name for path in paths], "hardware": runs[-1]["hardware"], **result}
    Path(args.out).write_text(json.dumps(record, indent=1), encoding="utf-8")
    speeds = result["speeds"]
    print(f"CPU {speeds['cpu'] / GB:.1f} GB/s, PCIe {speeds['pcie'] / GB:.1f} GB/s, SSD {speeds['ssd'] / GB:.1f} GB/s, GPU {speeds['gpu'] / GB:.0f} GB/s, overlap {speeds['overlap']:.0%}")
    for group in ("fit", "holdout"):
        print(f"\n{'used for the fit' if group == 'fit' else 'held back: not used for the fit'}")
        for run in result[group]:
            print(f"  {run['model']:10} {run['name']:54} predicted {run['predicted_tps']:5.1f}  measured {run['measured_tps']:5.1f}  {run['error']:+.0%}")


def plan(args) -> None:
    from tierserve.costmodel import Speeds
    from tierserve.engines.base import ENGINE_RAM, RAM_MARGIN, VRAM_MARGIN, free_ram
    from tierserve.hardware import gpu
    from tierserve.planner import Machine, choose, ways

    known = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    card = gpu()
    if args.vram is None and card is None:
        raise ValueError("no NVIDIA card found; give its free memory with --vram")
    machine = Machine(
        vram=int(args.vram * GIB) if args.vram else card["free_mib"] * 2**20 - VRAM_MARGIN,
        ram=int(args.ram * GIB) if args.ram else free_ram() - RAM_MARGIN,
        gpu_overhead={arch: int(mib * 2**20) for arch, mib in known["gpu_overhead_mib"].items()},
        engine_ram=ENGINE_RAM,
        speeds=Speeds(**known["speeds"]),
        hit_curves=known["hit_curves"],
        cpu_shares={float(share): left for share, left in known["cpu_shares"].items()},
    )
    models = [read_model(os.path.expandvars(source), cache_dir=Path(os.environ["TIERSERVE_DATA"]) / "headers") for source in args.model]
    best = choose(models, machine, args.context, args.users, args.kv, args.prefer)
    print(f"{best.model.source.rsplit('/', 1)[-1]}: about {best.tokens_per_second:.0f} tokens/s for one conversation, without drafting")
    print(f"  why      {best.reason}")
    print(f"  GPU      {best.vram / GIB:.1f} of {machine.vram / GIB:.1f} GiB")
    print(f"  RAM      {best.ram / GIB:.1f} of {machine.ram / GIB:.1f} GiB that can be used")
    print(f"  settings {best.settings}")
    if args.save:
        record = {
            "predicted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": best.model.source,
            "model_bytes": best.model.file_bytes,
            "machine": {"vram_bytes": machine.vram, "ram_bytes": machine.ram, **known["speeds"]},
            "calibrated_on": known["calibrated_on"],
            "best": _describe(best),
            "all": [_describe(way) for way in ways(best.model, machine, args.context, args.users, args.kv)],
        }
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(f"  saved to {args.save}")


def _describe(plan) -> dict:
    return {key: getattr(plan, key) for key in ("settings", "tokens_per_second", "vram", "ram", "ssd_share", "reason")}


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

    p = commands.add_parser("quality", help="ask short questions with known answers, to catch broken output")
    p.add_argument("suite")
    p.add_argument("run_name", help="which run of the suite to use")
    p.add_argument("--questions", type=int, default=100)
    p.add_argument("--out", default="results/quality.json")
    p.add_argument("--engine")
    p.set_defaults(run=quality)

    p = commands.add_parser("check", help="compare a saved prediction with the measurements")
    p.add_argument("prediction")
    p.add_argument("--results", default="results/raw")
    p.add_argument("--plot", help="also draw the comparison, as an SVG file")
    p.add_argument("--limit", type=float, default=20, help="largest error that counts as right in the plot, in %%")
    p.set_defaults(run=check)

    p = commands.add_parser("report", help="print the results table")
    p.add_argument("--results", default="results/raw")
    p.set_defaults(run=report)

    p = commands.add_parser("experts", help="show how unevenly the experts are used, from trace runs")
    p.add_argument("--results", default="results/raw")
    p.add_argument("--out", default="results/expert-use.json")
    p.set_defaults(run=experts)

    p = commands.add_parser("calibrate", help="learn this PC's speeds from benchmark results")
    p.add_argument("model", nargs="+", help="the local model files that were benchmarked")
    p.add_argument("--results", default="results/raw")
    p.add_argument("--out", default="results/calibration.json")
    p.set_defaults(run=calibrate_speeds)

    p = commands.add_parser("plan", help="choose settings and predict speed, before downloading a model")
    p.add_argument("model", nargs="+", help=model_help + "; several builds can be compared")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--users", type=int, default=1)
    p.add_argument("--kv", choices=KV_BYTES, default="q8_0")
    p.add_argument("--prefer", choices=("speed", "quality"), default="speed")
    p.add_argument("--vram", type=float, help="GiB (default: what is free now)")
    p.add_argument("--ram", type=float, help="GiB the model may use (default: what is free now, less a margin)")
    p.add_argument("--calibration", default="results/calibration.json")
    p.add_argument("--save", help="write the prediction to a file, to compare it with a measurement later")
    p.set_defaults(run=plan)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (GGUFError, EngineError, CannotRun, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
