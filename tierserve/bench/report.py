"""Turn the raw JSON files into a table. Nothing here is typed by hand."""

import json
import statistics
from pathlib import Path

HEADER = "| Configuration | Decode tok/s | Prompt tok/s | First token s | GPU memory GiB | RAM held GB | Cache hits | SSD read GB |"


def load(folder) -> list[dict]:
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in Path(folder).glob("*.json")]
    return sorted(runs, key=lambda run: run["started_at"])


def table(folder) -> str:
    """Median (lowest-highest) over all measured requests of each configuration."""
    rows = [HEADER, "|---" * 8 + "|"]
    for run in load(folder):
        if run["status"] != "ok":
            rows.append(f"| {run['name']} | failed: {' '.join(run['error'].split())[:120]} | | | | | | |")
            continue
        used = run["memory"]["gpu_used_mib"]
        log = run["engine_log"]
        looked_up = log.get("cache_hits", 0) + log.get("cache_misses", 0)
        cells = [
            run["name"],
            _spread(run, "decode_tps"),
            _spread(run, "prompt_tps"),
            _spread(run, "ttft_seconds"),
            f"{used / 1024:.1f}" if used is not None else "",
            f"{run['memory']['process_rss_bytes'] / 1e9:.1f}",
            f"{log['cache_hits'] / looked_up:.0%}" if looked_up else "",
            f"{run['disk_read_bytes'] / 1e9:.1f}",
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _spread(run, key) -> str:
    values = [request[key] for request in run["requests"]]
    return f"{statistics.median(values):.1f} ({min(values):.1f}-{max(values):.1f})"
