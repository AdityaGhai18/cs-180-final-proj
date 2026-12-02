"""Aggregate run directories into per-experiment markdown tables.

Layout read: ``<root>/<exp>/<clip with "/" -> "__">/<method>/<run_id>/`` holding
``run.json`` + ``metrics.json`` (offline runs) or ``replay.json`` (replay runs).
"""
from __future__ import annotations

import json
from pathlib import Path

from .runlog import RUNS_DIR

DEFAULT_COLUMNS = [
    "clip", "method", "label",
    "slip.median", "slip.p95", "slip.missing_frac",
    "coverage.mean", "coverage.frac_below_0_5",
    "jumps", "lost_frac",
    "timing_ms.update_p50", "timing_ms.update_p95",
    "replay.fps", "replay.latency_p50_ms", "replay.latency_p95_ms",
    "replay.precision", "replay.device",
    "realtime.fps", "realtime.latency_p50_ms", "realtime.latency_p95_ms",
    "realtime.budget_ms_per_100", "realtime.worker_kind",
]
ALWAYS = ["landmark_strength", "controls"]


def _flatten(d: dict, prefix: str) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


# Mask sources that make a run a control whatever its run.json says: Exp 1 runs before the
# final-review fix logged quad_from_corners runs with control=false.
CONTROL_MASKS = {"quad_from_corners"}


def _is_control(doc: dict) -> bool:
    """A run.json / replay.json is a control if it says so, used controls, or used a control mask."""
    return bool(doc.get("control") or doc.get("controls_used") or doc.get("mask_source") in CONTROL_MASKS)


def collect_runs(exp: str, root: Path = RUNS_DIR,
                 expected: list[tuple[str, str, str]] | None = None,
                 *, replay_repeats: int | None = None) -> list[dict]:
    """Latest complete run per (clip, method, label), replay metrics merged as ``replay.*``.

    ``expected`` (clip, method, label) keys with no run get a stub row (``run_dir`` ""),
    so "not run yet" shows as empty cells instead of a missing row.
    When ``replay_repeats`` is set, replay runs must declare and store that many repeats.
    """
    base = Path(root) / exp
    offline: dict[tuple, tuple[str, dict]] = {}
    replays: dict[tuple, tuple[str, dict]] = {}
    realtimes: dict[tuple, tuple[str, dict]] = {}
    for run_dir in sorted(p for p in base.glob("*/*/*") if p.is_dir()):
        run, metrics, replay, realtime = (
            _load(run_dir / n) for n in ("run.json", "metrics.json", "replay.json", "realtime.json"))
        clip = run_dir.parents[1].name.replace("__", "/")
        method = run_dir.parent.name
        if run is not None:
            if run.get("status") != "complete" or metrics is None:
                continue
            key = (clip, method, (run.get("config") or {}).get("label") or "")
            row = {"clip": clip, "method": method, "label": key[2],
                   "landmark_strength": run.get("landmark_strength"),
                   "controls": "control" if _is_control(run) else "",
                   "run_dir": str(run_dir), **_flatten(metrics, "")}
            if key not in offline or run_dir.name > offline[key][0]:
                offline[key] = (run_dir.name, row)
        elif replay is not None:
            if replay_repeats is not None:
                records = replay.get("per_repeat")
                if (replay.get("repeats") != replay_repeats or not isinstance(records, list)
                        or len(records) != replay_repeats or not all(isinstance(r, dict) for r in records)):
                    continue
            key = (clip, method, (replay.get("config") or {}).get("label") or "")
            if key not in replays or run_dir.name > replays[key][0]:
                replays[key] = (run_dir.name, {"controls": "control" if _is_control(replay) else "",
                                               "run_dir": str(run_dir),
                                               **_flatten({k: v for k, v in replay.items()
                                                           if k not in ("per_repeat", "config", "controls_used")},
                                                          "replay.")})
        elif realtime is not None:
            key = (clip, method, (realtime.get("config") or {}).get("label") or "")
            if key not in realtimes or run_dir.name > realtimes[key][0]:
                realtimes[key] = (run_dir.name, {
                    "controls": "control" if _is_control(realtime) else "",
                    "run_dir": str(run_dir),
                    **_flatten({k: v for k, v in realtime.items()
                                if k not in ("per_repeat", "per_frame", "per_job", "config",
                                             "controls_used")}, "realtime."),
                })
    rows = []
    for key in sorted(set(offline) | set(replays) | set(realtimes) | set(expected or ())):
        if key not in offline and key not in replays and key not in realtimes:
            rows.append({"clip": key[0], "method": key[1], "label": key[2], "landmark_strength": None,
                         "controls": "", "run_dir": ""})
            continue
        if key in offline:
            row = dict(offline[key][1])
        elif key in replays:
            row = {"clip": key[0], "method": key[1], "label": key[2], "landmark_strength": None,
                   "controls": replays[key][1]["controls"], "run_dir": replays[key][1]["run_dir"]}
        else:
            row = {"clip": key[0], "method": key[1], "label": key[2], "landmark_strength": None,
                   "controls": realtimes[key][1]["controls"], "run_dir": realtimes[key][1]["run_dir"]}
        if key in replays:
            row.update({k: v for k, v in replays[key][1].items() if k.startswith("replay.")})
            row["controls"] = row["controls"] or replays[key][1]["controls"]
            row["landmark_strength"] = row["landmark_strength"] or row.get("replay.landmark_strength")
        if key in realtimes:
            row.update({k: v for k, v in realtimes[key][1].items() if k.startswith("realtime.")})
            row["controls"] = row["controls"] or realtimes[key][1]["controls"]
            row["landmark_strength"] = (row["landmark_strength"] or
                                         row.get("realtime.landmark_strength"))
        rows.append(row)
    return rows


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return "" if v != v else f"{v:.4g}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    """Markdown table; ``landmark_strength`` and ``controls`` are always shown. Missing cells are empty."""
    cols = list(columns) + [c for c in ALWAYS if c not in columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(_cell(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"
