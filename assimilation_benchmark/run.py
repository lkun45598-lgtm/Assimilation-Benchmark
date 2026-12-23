"""Prepare shared inputs, run one or more updates, and save independent results."""

import csv
import json
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from assimilation_benchmark import checkpoint
from assimilation_benchmark.config import compose_config, load_saved
from assimilation_benchmark.dataset import select
from assimilation_benchmark.inputs import (
    advance,
    check,
    prepare,
    prepared_case,
    read_inputs,
    read_reference,
    read_solver_state,
    reference_path,
    timed_batch,
)
from assimilation_benchmark.methods import NoDA
from assimilation_benchmark.report import score_method, write_rows


def replay_background(cfg, first):
    if not cfg.background_run:
        if cfg.frame != cfg.frames[1]:
            raise ValueError("Later replay frames need background_run=<run>/<method>")
        return first
    source = Path(cfg.background_run)
    cfg.background_run = str(source.resolve())
    previous = load_saved(source.parent / "config.yaml")
    if (
        previous.input_id != cfg.input_id
        or previous.task != "cycle"
        or source.name not in previous.method
        or (source / "failure.json").exists()
    ):
        raise ValueError("Replay requires a cycling background from these inputs")
    if "run_id" in previous:
        cfg.background_source = [previous.run_id, source.name, cfg.frame]
    return np.load(source / f"background_{cfg.frame}.npy")


def save_config(cfg, output):
    tmp = output / "config.tmp"
    OmegaConf.save(cfg, tmp, resolve=True)
    tmp.replace(output / "config.yaml")


def initialize_method(cfg, name, case, first):
    """Build a method and resolve its input, output and propagation policy."""
    method = instantiate(cfg.method[name])
    method.initialize(case.spec, cfg.analysis_seed)
    point = getattr(method, "point", False)
    samples = getattr(method, "samples", None)
    propagation = getattr(method, "propagation", "mean" if point else "members")
    if propagation not in ("mean", "members") or (
        samples is not None and (type(samples) is not int or samples < 1)
    ):
        raise ValueError("Use positive integer samples and mean or members propagation")
    if (
        cfg.task == "cycle"
        and not point
        and len(first) > 1
        and (propagation == "mean" or samples == 1)
    ):
        raise ValueError("Cannot reconstruct an ensemble from one propagated state")
    return method, dict(
        access="mean" if point else "ensemble",
        samples=samples,
        propagation=propagation if cfg.task == "cycle" else "none",
        forecast_members=(
            1 if propagation == "mean" else samples or (1 if point else len(first))
        )
        if cfg.task == "cycle"
        else 0,
        control=type(method) is NoDA,
        provenance=getattr(method, "provenance", {}),
    )


def update(method, case, view, obs, samples):
    """Give the plugin a read-only working copy and check the native result."""
    view.setflags(write=False)
    analysis = method.update(view, obs, lambda x: case.observe(x, obs))
    check(case, analysis, (samples or len(view), *case.spec.shape))
    return analysis


def run_method(cfg, name, case, times, batches, first, folder, costs, progress):
    method, policy = initialize_method(cfg, name, case, first)
    point = policy["access"] == "mean"
    propagation = policy["propagation"]
    cfg.policies[name] = policy
    # Preserve the method's comparison policy if the cycle stops between updates.
    save_config(cfg, folder.parent)
    forecast = first.mean(0, keepdims=True) if point else first
    frames = cfg.frames
    origin = cfg.forecast_origin
    done, branch = 0, None
    if cfg.checkpoint and (folder / "checkpoint.pkl").exists():
        done, branch, analysis = checkpoint.restart(folder, method, case, costs, frames)
    for i, obs in enumerate(batches, 1):
        frame = frames[i]
        if i <= done or (cfg.task == "replay" and frame != cfg.frame):
            continue
        if i > 1 and cfg.task == "cycle":
            progress.update(stage="forecast", frame=frame)
            start = analysis.mean(0, keepdims=True) if propagation == "mean" else analysis
            forecast = advance(case, start, times, frames[i - 1], frame, name, costs)
        progress.update(stage="background", frame=frame)
        obs = timed_batch(obs, times, frames, i)
        background = (
            forecast.mean(0, keepdims=True) if point and len(forecast) > 1 else forecast
        )
        np.save(folder / f"background_{frame}.npy", background)
        if origin is not None and i == origin + 1:
            # The next background before its update is also the first free lead.
            branch = deepcopy(checkpoint.state(case))
            np.save(folder / f"free_{frame}.npy", forecast)

        progress["stage"] = "update"
        tick = time.perf_counter()
        seed = getattr(method, "next_seed", None)
        if obs.values.size:
            analysis = update(method, case, background.copy(), obs, policy["samples"])
        else:
            # No new draw or artificial collapse of a propagated ensemble in a gap.
            analysis = forecast.copy()
        costs.append(
            dict(
                label=name + "/update",
                frame=frame,
                members=len(analysis),
                input_members=len(background),
                seconds=time.perf_counter() - tick,
                observations=len(obs.values),
                seed=seed if obs.values.size else None,
            )
        )
        path = folder / f"analysis_{frame}.npy"
        if cfg.checkpoint and cfg.task == "cycle":
            progress["stage"] = "checkpoint"
            checkpoint.commit(path, analysis, i, method, case, branch, costs)
        else:
            np.save(path, analysis)
        if cfg.task == "replay":
            return
    if origin is not None and origin + 1 < len(batches):
        free = np.load(folder / f"free_{frames[origin + 1]}.npy")
        free_case = instantiate(cfg.case)
        checkpoint.restore(free_case, branch)
        for i in range(origin + 2, len(frames)):
            progress.update(stage="free", frame=frames[i])
            free = advance(
                free_case, free, times, frames[i - 1], frames[i], name + "/free", costs
            )
            np.save(folder / f"free_{frames[i]}.npy", free)


def run(cfg, output, overrides=(), *, resuming=False):
    cfg = OmegaConf.merge(
        dict(
            action="run",
            checkpoint=False,
            inputs=None,
            input_id=None,
            reference=None,
            score=True,
            task="cycle",
            frame=None,
            background_run=None,
        ),
        OmegaConf.to_container(cfg),
    )
    costs = []
    solver_state = None
    if cfg.action not in ("run", "prepare") or cfg.task not in ("cycle", "replay"):
        raise ValueError("Use action=prepare or run, task=cycle or replay")
    if cfg.inputs:
        if cfg.action == "prepare":
            raise ValueError("Preparation writes to output=, omit inputs=")
        folder = Path(cfg.inputs)
        meta = load_saved(folder / "experiment.yaml")
        if (resuming or cfg.get("sample_info")) and cfg.input_id != meta.input_id:
            raise ValueError("Sample index does not match prepared input_id")
        for key in overrides:
            if key in ("frames", "obs_seed", "dataset", "case") or (
                key.startswith("case.") and key[5:] not in meta.runtime_keys
            ):
                raise ValueError(f"{key} is fixed by the prepared inputs")
        cfg.case = prepared_case(folder, meta, cfg.case)
        cfg.frames, cfg.obs_seed = meta.frames, meta.obs_seed
        case = instantiate(cfg.case)
        times, batches = read_inputs(folder, meta)
        first = np.load(folder / f"background_{cfg.frames[1]}.npy")
        check(case, first, (meta.members, *case.spec.shape))
        cfg.input_id = meta.input_id
        cfg.dataset = meta.get("dataset")
        if meta.get("solver_state"):
            solver_state = read_solver_state(folder)
    else:
        if cfg.task == "replay":
            raise ValueError("Replay requires prepared inputs")
        folder = output
        case = instantiate(cfg.case)
        ref = Path(cfg.reference) if cfg.reference else reference_path(folder)
        times, batches, first, cfg.input_id = prepare(cfg, case, folder, ref, costs)
        if cfg.action == "prepare":
            (output / "timing.json").write_text(json.dumps(costs, indent=2))
            print(f"Prepared {folder}, reference {ref}")
            return
        solver_state = checkpoint.state(case)

    cfg.inputs = str(folder.resolve())
    cfg.reference = str(
        (Path(cfg.reference) if cfg.reference else reference_path(folder)).resolve()
    )
    if cfg.task == "replay":
        cfg.forecast_origin = None
        if cfg.frame is None:
            cfg.frame = cfg.frames[1]
        if cfg.frame not in cfg.frames[1:]:
            raise ValueError("Choose a prepared observation frame")
        first = replay_background(cfg, first)
        check(case, first, (len(first), *case.spec.shape))
    elif cfg.frame is not None or cfg.background_run:
        raise ValueError("frame and background_run are only for task=replay")
    elif (
        cfg.forecast_origin is not None
        and not 1 <= cfg.forecast_origin < len(cfg.frames) - 1
    ):
        raise ValueError(
            "Use an interior forecast_origin index or null to disable free forecasts"
        )
    if not resuming:
        cfg.run_id = datetime.now().astimezone().isoformat(timespec="microseconds")
        cfg.policies = {}
        save_config(cfg, output)
    refs = read_reference(cfg.reference, cfg.input_id) if cfg.score else None
    rows = []
    failures = []
    for name in cfg.method:
        dest = output / name
        dest.mkdir(exist_ok=resuming)
        failure = dest / "failure.json"
        timing = dest / "timing.json"
        if resuming and timing.exists() and not failure.exists():
            costs.extend(json.loads(timing.read_text()))
            if refs is not None:
                with (dest / "metrics.csv").open(encoding="utf-8") as f:
                    rows.extend(csv.DictReader(f))
            continue
        progress = dict(stage="initialize", frame=None)
        current = []
        try:
            case = instantiate(cfg.case)
            if not (resuming and (dest / "checkpoint.pkl").exists()):
                if resuming and any(dest.glob("analysis_*.npy")):
                    raise ValueError(
                        f"Missing checkpoint for existing analyses in {dest}"
                    )
                checkpoint.restore(case, deepcopy(solver_state))
            run_method(cfg, name, case, times, batches, first, dest, current, progress)
            if refs is not None:
                progress.update(stage="score", frame=None)
                rows.extend(score_method(cfg, case, times, batches, refs, dest, progress))
                write_rows(output / "metrics.csv", rows)
            if failure.exists():
                failure.rename(dest / f"failure_{time.time_ns()}.json")
        except (Exception, KeyboardInterrupt) as exc:
            failure.write_text(
                json.dumps(dict(**progress, error=str(exc) or type(exc).__name__), indent=2)
            )
            if isinstance(exc, KeyboardInterrupt) or len(cfg.method) == 1:
                raise
            failures.append(f"{name}: {exc}")
        finally:
            costs.extend(current)
            tmp = timing.with_suffix(".tmp")
            tmp.write_text(json.dumps(current, indent=2))
            tmp.replace(timing)
            (output / "timing.json").write_text(json.dumps(costs, indent=2))
    if failures:
        raise RuntimeError("Failed methods: " + "; ".join(failures))
    print(
        f"Saved {len(rows)} metric rows in {output}"
        if cfg.score
        else f"Saved states in {output}, scoring pending"
    )


def resume(output):
    cfg = load_saved(output / "config.yaml")
    if not cfg.get("checkpoint") or cfg.task != "cycle":
        raise ValueError("Resume requires a cycle started with checkpoint=true")
    run(cfg, output, resuming=True)


def run_suite(cfg, output, overrides):
    fixed = {
        "inputs",
        "reference",
        "action",
        "task",
        "forecast_origin",
    }
    if fixed.intersection(overrides):
        raise ValueError("The sample index sets inputs, references and task schedule")
    samples = select(Path(cfg.suite), cfg.split, cfg.sample)
    if cfg.frame is not None or cfg.background_run:
        if cfg.sample is None or samples[0]["task"] != "replay":
            raise ValueError("Select one replay sample to set frame or background_run")
        item = samples[0]
        if item["frame"] is not None or item["background_run"]:
            raise ValueError("The sample index already sets the replay schedule")
        item.update(frame=cfg.frame, background_run=cfg.background_run)
    # Save the entire denominator before running a solver, including unstarted jobs.
    OmegaConf.save(
        OmegaConf.load(Path(cfg.suite) / "dataset.yaml"), output / "dataset.yaml"
    )
    write_rows(
        output / "plan.csv",
        [
            dict(
                **item["sample_info"],
                input_id=item["input_id"],
                task=item["task"],
                forecast_origin=item["forecast_origin"],
                frame=item["frame"],
                background_run=item["background_run"],
                method=name,
            )
            for item in samples
            for name in cfg.method
        ],
    )
    results = []
    for item in samples:
        key = item["sample_info"]["sample_id"]
        folder = output / key
        folder.mkdir()
        try:
            run(OmegaConf.merge(OmegaConf.to_container(cfg), item), folder, overrides)
            error = ""
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"{key} failed: {error}", file=sys.stderr)
        results.append(dict(sample_id=key, error=error))
        write_rows(output / "status.csv", results)
    if any(row["error"] for row in results):
        raise RuntimeError(f"Failed samples, see {output / 'status.csv'}")


def main(args):
    """Prepare inputs, run a sample or suite, or resume with resume=PATH."""
    config = compose_config(args)
    if config.resume:
        if len(args) != 1:
            raise ValueError(
                "Use resume=<run directory> alone to reuse the saved configuration"
            )
        resume(Path(config.resume))
        return
    folder = Path(config.output or datetime.now().strftime("runs/%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True, exist_ok=False)
    overrides = [arg.split("=", 1)[0].lstrip("+~") for arg in args]
    if config.suite:
        run_suite(config, folder, overrides)
    elif config.sample is not None:
        raise ValueError("sample requires suite")
    else:
        run(config, folder, overrides)
