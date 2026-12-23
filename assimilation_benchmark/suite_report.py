"""Compare local suites with the same sample plan, keeping independent parents equal."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from omegaconf import OmegaConf

from assimilation_benchmark.config import load_saved
from assimilation_benchmark.metrics import improvement
from assimilation_benchmark.report import METRICS, write_rows

EXPERIMENT = (
    "dataset_name",
    "dataset_version",
    "system",
    "metrics_version",
    "split",
    "scenario",
)
CONDITION = (
    "task",
    "stage",
    "channel",
    "region",
    "lead",
    "time_unit",
    "access",
    "propagation",
    "forecast_members",
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def job(root, plan):
    """Account for failures and jobs that never reached run_method."""
    folder = root / plan["sample_id"] / plan["method"]
    failure, timing, scores = (
        folder / f for f in ("failure.json", "timing.json", "metrics.csv")
    )
    error = json.loads(failure.read_text()) if failure.exists() else {}
    steps = json.loads(timing.read_text()) if timing.exists() else []
    status = "failed" if error else "incomplete" if not timing.exists() else "unscored"
    rows = []
    if status == "unscored" and scores.exists():
        rows = read_csv(scores)
        if rows:
            status = "scored"
    updates = [s for s in steps if s["label"].endswith("/update")]
    forecasts = [s for s in steps if not s["label"].endswith("/update")]
    return dict(
        **plan,
        run=str(root),
        run_id=None,
        analysis_seed=None,
        status=status,
        failed_stage=error.get("stage"),
        failed_frame=error.get("frame"),
        error=error.get("error"),
        update_seconds=sum(s["seconds"] for s in updates),
        forecast_seconds=sum(s["seconds"] for s in forecasts),
        advanced_members=sum(s["members"] for s in forecasts),
    ), rows


def read_suites(roots):
    jobs, scores = [], []
    reference, release = None, None
    configs = {}
    replays = {}
    for root in roots:
        description = OmegaConf.load(root / "dataset.yaml")
        plan = read_csv(root / "plan.csv")
        # Each invocation may supply different methods, but evaluates the same samples.
        # Old plans omit replay fields. Compare source identities, not local paths.
        for item in plan:
            item.setdefault("frame", "")
            item.setdefault("background_run", "")
        samples = {
            r["sample_id"]: {
                k: v for k, v in r.items() if k not in ("method", "background_run")
            }
            for r in plan
        }
        if reference is not None and (reference != samples or release != description):
            raise ValueError("Suite release or sample schedules differ")
        reference, release = samples, description
        status = root / "status.csv"
        errors = (
            {r["sample_id"]: r["error"] for r in read_csv(status)}
            if status.exists()
            else {}
        )
        runs = {}
        for item in plan:
            record, rows = job(root, item)
            jobs.append(record)
            sample, method = item["sample_id"], item["method"]
            config = root / sample / "config.yaml"
            if sample not in runs and config.exists():
                runs[sample] = load_saved(config)
            if sample in runs:
                cfg = runs[sample]
                record.update(run_id=cfg.run_id, analysis_seed=cfg.analysis_seed)
            if record["status"] == "incomplete" and errors.get(sample):
                record["error"] = errors[sample]
                if sample not in runs or not any(
                    (root / sample / m).exists() for m in runs[sample].method
                ):
                    record.update(status="failed", failed_stage="prepare")
            if not rows:
                continue
            cfg = runs[sample]
            if cfg.task == "replay":
                source = cfg.get("background_source", cfg.get("background_run"))
                identity = (cfg.frame, source)
                if (
                    cfg.frame != int(item["frame"] or cfg.frames[1])
                    or replays.setdefault(sample, identity) != identity
                ):
                    raise ValueError(f"Replay frame or background differs for {sample}")
            settings = cfg.method[method]
            if configs.setdefault(method, settings) != settings:
                raise ValueError(
                    f"Different configurations for {method}. Use distinct method names"
                )
            if (
                cfg.input_id != item["input_id"]
                or cfg.task != item["task"]
                or str(cfg.forecast_origin or "") != item["forecast_origin"]
            ):
                raise ValueError(f"Run does not match plan for {sample}")
            for row in rows:
                if cfg.task == "replay" and int(row["frame"]) != cfg.frame:
                    raise ValueError(f"Wrong replay frame for {sample}")
                if any(
                    row[k] != item[k]
                    for k in (
                        *EXPERIMENT,
                        "sample_id",
                        "input_id",
                        "parent_id",
                        "method",
                    )
                ):
                    raise ValueError(f"Scores do not match plan for {sample}")
                scores.append(dict(run=str(root), **row))
    return jobs, scores


def coverage(jobs):
    groups = defaultdict(lambda: defaultdict(list))
    keys = (*EXPERIMENT, "task", "method")
    for j in jobs:
        groups[tuple(j[k] for k in keys)][j["parent_id"]].append(j["status"])
    for key, parents in groups.items():
        counts = Counter(s for statuses in parents.values() for s in statuses)
        complete = sum(
            all(s == "scored" for s in statuses) for statuses in parents.values()
        )
        yield dict(
            zip(keys, key),
            planned=len(parents),
            completed=complete,
            completion_pct=100 * complete / len(parents),
            jobs=counts.total(),
            scored=counts["scored"],
            failed=counts["failed"],
            incomplete=counts["incomplete"],
            unscored=counts["unscored"],
        )


def paired_means(entries, expected, methods, priors, info, incomplete):
    """Do not keep an easier subset of a parent's windows when a method fails."""
    windows = defaultdict(set)
    for _, parent, sample, _ in entries:
        windows[parent].add(sample)
    paired = defaultdict(dict)
    for parent, samples in windows.items():
        if any(
            (info["scenario"], info["task"], parent, m) in incomplete for m in methods
        ):
            continue
        values, backgrounds = defaultdict(list), defaultdict(list)
        for sample in sorted(samples):
            runs = [
                (m, parent, sample, run)
                for m in methods
                for run in sorted(expected[m, sample])
            ]
            first = entries.get(runs[0])
            if not first or any(
                entries.get(r, {}).keys() != first.keys() for r in runs
            ):
                break
            for identity in runs:
                m = identity[0]
                values[m].append(mean(entries[identity].values()))
                if info["metric"] == "rmse" and info["stage"] == "analysis":
                    backgrounds[m].append(
                        mean(
                            priors[identity, info["channel"], info["region"], f]
                            for f in first
                        )
                    )
        else:
            for m in methods:
                paired[m][parent] = (
                    mean(values[m]),
                    mean(backgrounds[m]) if backgrounds[m] else None,
                )
    return paired


def compare(jobs, scores, metric="rmse"):
    """Match the same frames within each sample before reducing seeds and windows."""
    expected = defaultdict(set)
    incomplete = set()
    for j in jobs:
        expected[j["method"], j["sample_id"]].add(j["run"])
        if j["status"] != "scored":
            tasks = ["T1"] if j["task"] == "replay" else ["T2"]
            if j.get("forecast_origin"):
                tasks.append("T3")
            for task in tasks:
                incomplete.add((j["scenario"], task, j["parent_id"], j["method"]))
    keys = (*EXPERIMENT, *CONDITION)
    if metric == "crps":
        keys += ("crps_estimator", "members")
    groups = defaultdict(lambda: defaultdict(dict))
    controls = set()
    priors = {}
    for r in scores:
        if r.get(metric) in ("", None):
            continue
        key = tuple(r.get(k, "") for k in keys)
        identity = (r["method"], r["parent_id"], r["sample_id"], r["run"])
        frame = (r["frame"], r["time"], r["origin"])
        data = groups[key][identity]
        value = float(r[metric])
        if frame in data or not isfinite(value):
            raise ValueError(f"Duplicate or nonfinite score for {identity} at {frame}")
        data[frame] = value
        if r["control"] == "True":
            controls.add(r["method"])
        if metric == "rmse" and r["stage"] == "background":
            priors[identity, r.get("channel", ""), r.get("region", ""), frame] = value

    details, summary = [], []
    for key, entries in groups.items():
        info = dict(zip(keys, key), metric=metric)
        methods = sorted({m for m, _, _, _ in entries})
        baselines = controls.intersection(methods)
        baseline = next(iter(baselines)) if len(baselines) == 1 else None
        paired = paired_means(entries, expected, methods, priors, info, incomplete)
        for m, by_parent in paired.items():
            control = paired.get(baseline, {})
            for parent, (value, prior) in by_parent.items():
                ref = control[parent][0] if control else None
                details.append(
                    dict(
                        **info,
                        method=m,
                        parent_id=parent,
                        value=value,
                        prior=prior,
                        baseline_method=baseline,
                        baseline=ref,
                        difference=value - ref if ref is not None else None,
                    )
                )
            value = mean(v for v, _ in by_parent.values())
            differences = (
                [v - control[p][0] for p, (v, _) in by_parent.items()]
                if control
                else []
            )
            ref = mean(v for v, _ in control.values()) if control else None
            backgrounds = [p for _, p in by_parent.values() if p is not None]
            prior = mean(backgrounds) if backgrounds else None
            summary.append(
                dict(
                    **info,
                    method=m,
                    parents=len(by_parent),
                    difference_se=stdev(differences) / sqrt(len(differences))
                    if len(differences) > 1
                    else None,
                    value=value,
                    baseline_method=baseline,
                    baseline=ref,
                    improvement_pct=improvement(value, ref)
                    if metric != "spread"
                    else None,
                    wins=sum(d < 0 for d in differences)
                    if control and metric != "spread"
                    else None,
                    prior=prior,
                    update_pct=improvement(value, prior),
                )
            )
    return details, summary


def report(roots, output, metric):
    jobs, scores = read_suites(roots)
    details, summary = compare(jobs, scores, metric)
    output.mkdir(parents=True)
    write_rows(output / "jobs.csv", jobs)
    write_rows(output / "coverage.csv", list(coverage(jobs)))
    if summary:
        write_rows(output / "trajectories.csv", details)
        write_rows(output / "summary.csv", summary)
    else:
        raise ValueError(f"No common {metric} scores. See {output / 'coverage.csv'}")


def main(argv):
    parser = argparse.ArgumentParser(
        prog="assimilation-benchmark suite-report", description=__doc__
    )
    parser.add_argument("suites", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metric", choices=METRICS, default="rmse")
    args = parser.parse_args(argv)
    report(args.suites, args.output, args.metric)
