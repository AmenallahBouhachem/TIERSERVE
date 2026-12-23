"""Compare a prediction that was written down earlier with what was measured."""

import statistics
from pathlib import PurePosixPath


def check_prediction(prediction: dict, runs: list[dict]) -> list[dict]:
    """One row per predicted configuration that was also measured, with exactly the same settings."""
    name, found = _file(prediction["model"]), []
    for way in prediction["all"]:
        for run in runs:
            if run["status"] != "ok" or _file(run["config"]["model"]) != name or not _same(way["settings"], run["config"]):
                continue
            measured = statistics.median(request["decode_tps"] for request in run["requests"])
            found.append(
                {
                    "name": run["name"],
                    "best": way["settings"] == prediction["best"]["settings"],
                    "predicted_tps": way["tokens_per_second"],
                    "measured_tps": measured,
                    "error": way["tokens_per_second"] / measured - 1,
                }
            )
    return found


def _same(settings, config) -> bool:
    special = config["draft"] or {"--spec-type", "--moe-cache-fit"} & set(config["extra"])
    return not special and all(_plain(config[key]) == _plain(value) for key, value in settings.items())


def _plain(value):
    return list(value) if isinstance(value, (list, tuple)) else value


def _file(source: str) -> str:
    return PurePosixPath(source.replace("\\", "/")).name
