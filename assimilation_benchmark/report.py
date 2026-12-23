"""Score saved states or compare completed method runs without invoking a solver."""

import argparse
import csv
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from hydra.utils import instantiate

from assimilation_benchmark.config import load_saved
from assimilation_benchmark.inputs import (
    check,
    prepared_case,
    read_inputs,
    read_reference,
)
from assimilation_benchmark.metrics import improvement

METRICS = ("rmse", "crps", "nrmse", "relative_error", "spread")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score_method(cfg, case, times, batches, refs, folder, progress, *, save=True):
    rows = []
    policy = cfg.get("policies", {}).get(folder.name, {})
    calibration = cfg.get("calibration", {})
    tau = calibration.get("tau")
    last_obs = None
    last_at_origin = None
    origin = (
        cfg.frames[cfg.forecast_origin] if cfg.forecast_origin is not None else None
    )
    for i, obs in enumerate(batches, 1):
        frame = cfg.frames[i]
        if cfg.task == "replay" and frame != cfg.frame:
            continue
        progress["frame"] = frame
        time = times[frame]
        dt = time - times[cfg.frames[i - 1]]
        if frame == origin:
            last_at_origin = time if len(obs.values) else last_obs
        sites = len(np.unique(obs.positions, axis=0))
        prior = {}
        stages = ["background", "analysis"]
        if origin is not None and frame > origin:
            stages.append("free")
        for stage in stages:
            states = np.load(folder / f"{stage}_{frame}.npy")
            check(case, states, (len(states), *case.spec.shape))
            free = stage == "free"
            lead = time - times[origin] if free else 0.0
            previous = last_at_origin if free else last_obs
            for metrics in case.score(states, refs[i - 1], obs):
                key = (metrics.get("channel", ""), metrics.get("region", ""))
                scale = calibration.get("scales", {}).get(key[0])
                error = metrics.get("rmse")
                if stage == "background":
                    prior[key] = error
                rows.append(
                    dict(
                        input_id=cfg.input_id,
                        **cfg.get("sample_info", {}),
                        method=folder.name,
                        access=policy.get("access", "unknown"),
                        propagation=policy.get("propagation", "unknown"),
                        forecast_members=policy.get("forecast_members"),
                        control=policy.get("control", False),
                        task="T3" if free else ("T1" if cfg.task == "replay" else "T2"),
                        stage=stage,
                        frame=frame,
                        time=time,
                        time_unit=case.spec.time_unit,
                        dt=dt,
                        since_last_obs=time - previous
                        if previous is not None
                        else None,
                        dt_over_tau=dt / tau if tau else None,
                        origin=origin if free else None,
                        lead=lead,
                        lead_over_tau=lead / tau if tau else None,
                        members=len(states),
                        n_obs=0 if free else len(obs.values),
                        n_sites=0 if free else sites,
                        nrmse=error / scale if scale and error is not None else None,
                        update_pct=improvement(error, prior.get(key))
                        if stage == "analysis"
                        else None,
                        crps_estimator=getattr(case, "crps_estimator", ""),
                        **metrics,
                    )
                )
        if len(obs.values):
            last_obs = time
    if save:
        write_rows(folder / "metrics.csv", rows)
    return rows


def collect(paths, rescore=False, inputs=None, reference=None, through=None):
    """A report compares one input version and one task/forecast schedule."""
    rows = []
    comparison = None
    partial = through is not None
    for root in paths:
        cfg = load_saved(root / "config.yaml")
        if partial:
            if cfg.task != "cycle" or through not in cfg.frames[1:]:
                raise ValueError("--through requires a scheduled cycle frame")
            cfg.forecast_origin = None  # T2 only. Free forecasts may not exist yet.
        key = (
            cfg.input_id,
            cfg.task,
            cfg.frame,
            cfg.get("background_source", cfg.background_run),
            cfg.forecast_origin,
            cfg.get("sample_info"),
            cfg.get("calibration"),
        )
        if comparison is not None and key != comparison:
            raise ValueError(
                "Different inputs, replay backgrounds or forecast schedules"
            )
        comparison = key
        if rescore or partial:
            folder = inputs or Path(cfg.inputs)
            meta = load_saved(folder / "experiment.yaml")
            if meta.input_id != cfg.input_id:
                raise ValueError("Run and input versions differ")
            times, batches = read_inputs(folder, meta)
            if partial:
                batches = batches[: cfg.frames.index(through)]
            refs = read_reference(reference or cfg.reference, cfg.input_id)
            settings = prepared_case(folder, meta, cfg.case)
        completed = []
        for name in cfg.method:
            dest = root / name
            if not partial and (
                not (dest / "timing.json").exists() or (dest / "failure.json").exists()
            ):
                print(f"Excluded failed or incomplete method: {dest}", file=sys.stderr)
                continue
            if rescore or partial:
                completed.extend(
                    score_method(
                        cfg,
                        instantiate(settings),
                        times,
                        batches,
                        refs,
                        dest,
                        {},
                        save=not partial,
                    )
                )
            else:
                if not (dest / "metrics.csv").exists():
                    raise ValueError(
                        f"{dest} needs scoring. Use --rescore with the reference."
                    )
                with (dest / "metrics.csv").open(encoding="utf-8") as f:
                    completed.extend(csv.DictReader(f))
        if rescore and not partial and completed:
            write_rows(root / "metrics.csv", completed)
        rows.extend(dict(run=str(root), **r) for r in completed)
    if not rows:
        raise ValueError("No completed results")
    return rows


def summary(rows, metric="rmse"):
    groups = defaultdict(dict)
    conditions = {}
    controls = set()
    for row in rows:
        if row.get(metric) in (None, ""):
            continue
        key = tuple(
            row.get(k, "")
            for k in ("run", "method", "task", "stage", "channel", "region", "lead")
        )
        frame = int(row["frame"])
        if frame in groups[key]:
            raise ValueError(f"Duplicate score for {key} at frame {frame}")
        groups[key][frame] = float(row[metric])
        conditions[key] = (
            *key[2:],
            row.get("access"),
            row.get("propagation"),
            str(row.get("forecast_members")),
            row.get("crps_estimator", "") if metric == "crps" else "",
            str(row.get("members", "")) if metric == "crps" else "",
        )
        if str(row.get("control")) == "True":
            controls.add(key)
    means = {
        key: float(np.mean(list(values.values()))) for key, values in groups.items()
    }
    # A single NoDA result may come from a separate run. Never choose among repeats.
    baselines = defaultdict(list)
    for key, value in means.items():
        conditions[key] += (frozenset(groups[key]),)
        if key in controls:
            baselines[conditions[key]].append((*key[:2], value))
    result = []
    for key, value in means.items():
        base = baselines[conditions[key]]
        run, name, denominator = base[0] if len(base) == 1 else (None, None, None)
        gain = improvement(value, denominator) if metric != "spread" else None
        result.append((*key, len(groups[key]), run, name, value, gain))
    return result


def main(argv):
    parser = argparse.ArgumentParser(
        prog="assimilation-benchmark report", description=__doc__
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--rescore", action="store_true", help="Recompute metrics from saved states"
    )
    parser.add_argument(
        "--inputs", type=Path, help="Relocated prepared inputs for --rescore"
    )
    parser.add_argument(
        "--reference", type=Path, help="Reference archive for --rescore"
    )
    parser.add_argument("--output", type=Path, help="Save combined per-frame metrics")
    parser.add_argument("--metric", choices=METRICS, default="rmse")
    parser.add_argument(
        "--through",
        type=int,
        help="Score only T2 through this frame, leaving runs intact",
    )
    args = parser.parse_args(argv)
    if not args.rescore and args.through is None and (args.inputs or args.reference):
        parser.error("--inputs and --reference require --rescore or --through")
    # Solver and DAPPER notices must not become rows in the CSV on stdout.
    with redirect_stdout(sys.stderr):
        rows = collect(
            args.runs, args.rescore, args.inputs, args.reference, args.through
        )
    stats = summary(rows, args.metric)
    if not stats:
        parser.error(f"No usable {args.metric} scores")
    if args.output:
        write_rows(args.output, rows)
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "run",
            "method",
            "task",
            "stage",
            "channel",
            "region",
            "lead",
            "frames",
            "baseline_run",
            "baseline_method",
            f"mean_{args.metric}",
            "improvement_pct",
        ]
    )
    writer.writerows(stats)
