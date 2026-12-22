"""Prepare shared inputs, run one or more updates, and save independent results."""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from inputs import advance, check, prepare, read_inputs, read_reference, reference_path
from report import score_method, write_rows


def replay_background(cfg, first):
    if not cfg.background_run:
        if cfg.frame != cfg.frames[1]:
            raise ValueError("Later replay frames need background_run=<run>/<method>")
        return first
    source = Path(cfg.background_run)
    cfg.background_run = str(source.resolve())
    previous = OmegaConf.load(source.parent / "config.yaml")
    if (
        previous.input_id != cfg.input_id
        or previous.task != "cycle"
        or source.name not in previous.method
        or (source / "failure.json").exists()
    ):
        raise ValueError("Replay requires a cycling background from these inputs")
    return np.load(source / f"background_{cfg.frame}.npy")


def run_method(cfg, name, case, times, batches, first, folder, costs, progress):
    method = instantiate(cfg.method[name])
    method.initialize(case.spec, cfg.analysis_seed)
    background = (
        first.mean(0, keepdims=True) if getattr(method, "point", False) else first.copy()
    )
    frames = cfg.frames
    origin = cfg.forecast_origin
    for i, obs in enumerate(batches, 1):
        frame = frames[i]
        if cfg.task == "replay" and frame != cfg.frame:
            continue
        progress.update(stage="background", frame=frame)
        np.save(folder / f"background_{frame}.npy", background)
        if origin is not None and i == origin + 1:
            # The next background before its update is also the first free lead.
            free = background.copy()
            np.save(folder / f"free_{frame}.npy", free)

        progress["stage"] = "update"
        tick = time.perf_counter()
        seed = getattr(method, "next_seed", None)
        if obs.values.size:
            analysis = method.update(
                background.copy(), obs, lambda x, batch=obs: case.observe(x, batch)
            )
        else:
            analysis = background.copy()
        costs.append(
            dict(
                label=name + "/update",
                frame=frame,
                members=len(analysis),
                seconds=time.perf_counter() - tick,
                observations=len(obs.values),
                seed=seed if obs.values.size else None,
            )
        )
        check(case, analysis, background.shape)
        np.save(folder / f"analysis_{frame}.npy", analysis)
        if cfg.task == "replay":
            return
        if i < len(batches):
            progress.update(stage="forecast", frame=frames[i + 1])
            background = advance(case, analysis, times, frame, frames[i + 1], name, costs)
    if origin is not None:
        for i in range(origin + 2, len(frames)):
            progress.update(stage="free", frame=frames[i])
            free = advance(
                case, free, times, frames[i - 1], frames[i], name + "/free", costs
            )
            np.save(folder / f"free_{frames[i]}.npy", free)


def run(cfg, output, overrides=()):
    cfg = OmegaConf.merge(
        dict(
            action="run",
            inputs=None,
            input_id=None,
            reference=None,
            score=True,
            task="cycle",
            frame=None,
            background_run=None,
        ),
        cfg,
    )
    costs = []
    if cfg.action not in ("run", "prepare") or cfg.task not in ("cycle", "replay"):
        raise ValueError("Use action=prepare or run, task=cycle or replay")
    if cfg.inputs:
        if cfg.action == "prepare":
            raise ValueError("Preparation writes to output=, omit inputs=")
        folder = Path(cfg.inputs)
        meta = OmegaConf.load(folder / "experiment.yaml")
        for key in overrides:
            if key in ("frames", "obs_seed", "dataset", "case") or (
                key.startswith("case.") and key[5:] not in meta.runtime_keys
            ):
                raise ValueError(f"{key} is fixed by the prepared inputs")
        settings = meta.case
        for key in meta.runtime_keys:
            settings[key] = cfg.case[key]
        cfg.case = settings
        cfg.frames, cfg.obs_seed = meta.frames, meta.obs_seed
        case = instantiate(cfg.case)
        times, batches = read_inputs(folder, meta)
        first = np.load(folder / f"background_{cfg.frames[1]}.npy")
        check(case, first, (meta.members, *case.spec.shape))
        cfg.input_id = meta.input_id
        cfg.dataset = meta.get("dataset")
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
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    refs = read_reference(cfg.reference, cfg.input_id) if cfg.score else None
    rows = []
    for name in cfg.method:
        dest = output / name
        dest.mkdir()
        progress = dict(stage="initialize", frame=None)
        current = []
        try:
            run_method(cfg, name, case, times, batches, first, dest, current, progress)
            if refs is not None:
                progress.update(stage="score", frame=None)
                rows.extend(score_method(cfg, case, times, batches, refs, dest, progress))
                write_rows(output / "metrics.csv", rows)
        except Exception as exc:
            (dest / "failure.json").write_text(
                json.dumps(dict(**progress, error=str(exc)), indent=2)
            )
            raise
        finally:
            costs.extend(current)
            (dest / "timing.json").write_text(json.dumps(current, indent=2))
            (output / "timing.json").write_text(json.dumps(costs, indent=2))
    print(
        f"Saved {len(rows)} metric rows in {output}"
        if cfg.score
        else f"Saved states in {output}, scoring pending"
    )


if __name__ == "__main__":
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parent / "conf"), version_base="1.3"
    ):
        config = compose(config_name="config", overrides=sys.argv[1:])
    folder = Path(config.output or datetime.now().strftime("runs/%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True, exist_ok=False)
    run(config, folder, [arg.split("=", 1)[0].lstrip("+~") for arg in sys.argv[1:]])
