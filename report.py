"""Score saved states or compare completed method runs without invoking a solver."""

import argparse
import csv
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from inputs import check, read_inputs, read_reference


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score_method(cfg, case, times, batches, refs, folder, progress):
    rows = []
    policy = cfg.get("policies", {}).get(folder.name, {})
    origin = cfg.frames[cfg.forecast_origin] if cfg.forecast_origin is not None else None
    for i, obs in enumerate(batches, 1):
        frame = cfg.frames[i]
        if cfg.task == "replay" and frame != cfg.frame:
            continue
        progress["frame"] = frame
        stages = ["background", "analysis"]
        if origin is not None and frame > origin:
            stages.append("free")
        for stage in stages:
            states = np.load(folder / f"{stage}_{frame}.npy")
            check(case, states, (len(states), *case.spec.shape))
            free = stage == "free"
            for metrics in case.score(states, refs[i - 1], obs):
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
                        time=times[frame],
                        origin=origin if free else None,
                        lead=times[frame] - times[origin] if free else 0.0,
                        members=len(states),
                        n_obs=0 if free else len(obs.values),
                        **metrics,
                    )
                )
    write_rows(folder / "metrics.csv", rows)
    return rows


def collect(paths, rescore=False, inputs=None, reference=None):
    """A report compares one input version and one task/forecast schedule."""
    rows = []
    comparison = None
    for root in paths:
        cfg = OmegaConf.load(root / "config.yaml")
        key = (
            cfg.input_id,
            cfg.task,
            cfg.frame,
            cfg.get("background_source", cfg.background_run),
            cfg.forecast_origin,
            cfg.get("sample_info"),
        )
        if comparison is not None and key != comparison:
            raise ValueError("Different inputs, replay backgrounds or forecast schedules")
        comparison = key
        if rescore:
            folder = inputs or Path(cfg.inputs)
            meta = OmegaConf.load(folder / "experiment.yaml")
            if meta.input_id != cfg.input_id:
                raise ValueError("Run and input versions differ")
            times, batches = read_inputs(folder, meta)
            refs = read_reference(reference or cfg.reference, cfg.input_id)
            case = instantiate(cfg.case)
        completed = []
        for name in cfg.method:
            dest = root / name
            if not (dest / "timing.json").exists() or (dest / "failure.json").exists():
                print(f"Excluded failed or incomplete method: {dest}", file=sys.stderr)
                continue
            if rescore:
                completed.extend(score_method(cfg, case, times, batches, refs, dest, {}))
            else:
                if not (dest / "metrics.csv").exists():
                    raise ValueError(
                        f"{dest} needs scoring. Use --rescore with the reference."
                    )
                with (dest / "metrics.csv").open(encoding="utf-8") as f:
                    completed.extend(csv.DictReader(f))
        if rescore and completed:
            write_rows(root / "metrics.csv", completed)
        rows.extend(dict(run=str(root), **r) for r in completed)
    if not rows:
        raise ValueError("No completed results")
    return rows


def summary(rows):
    groups = defaultdict(list)
    conditions = {}
    controls = set()
    for row in rows:
        if row["rmse"] in (None, ""):
            continue
        key = tuple(
            row.get(k, "")
            for k in ("run", "method", "task", "stage", "channel", "region", "lead")
        )
        groups[key].append(float(row["rmse"]))
        conditions[key] = (
            *key[2:],
            row.get("access"),
            row.get("propagation"),
            str(row.get("forecast_members")),
        )
        if str(row.get("control")) == "True":
            controls.add(key)
    means = {key: float(np.mean(values)) for key, values in groups.items()}
    # A single NoDA result may come from a separate run. Never choose among repeats.
    baselines = defaultdict(list)
    for key, value in means.items():
        if key in controls:
            baselines[conditions[key]].append((*key[:2], value))
    result = []
    for key, value in means.items():
        base = baselines[conditions[key]]
        run, name, denominator = base[0] if len(base) == 1 else (None, None, None)
        gain = 100 * (1 - value / denominator) if denominator else None
        result.append((*key, len(groups[key]), run, name, value, gain))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--rescore", action="store_true", help="Recompute metrics from saved states"
    )
    parser.add_argument(
        "--inputs", type=Path, help="Relocated prepared inputs for --rescore"
    )
    parser.add_argument("--reference", type=Path, help="Reference archive for --rescore")
    parser.add_argument("--output", type=Path, help="Save combined per-frame metrics")
    args = parser.parse_args()
    if not args.rescore and (args.inputs or args.reference):
        parser.error("--inputs and --reference require --rescore")
    # Solver and DAPPER notices must not become rows in the CSV on stdout.
    with redirect_stdout(sys.stderr):
        rows = collect(args.runs, args.rescore, args.inputs, args.reference)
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
            "mean_rmse",
            "improvement_pct",
        ]
    )
    writer.writerows(summary(rows))
