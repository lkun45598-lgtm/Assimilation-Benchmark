"""Shared-input comparison, cycling assimilation and free forecasts."""

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from contracts import Algorithm, Case
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf


def check(case, state, shape):
    if state.shape != shape or not np.isfinite(state).all():
        raise ValueError(f"Expected finite states with shape {shape}, got {state.shape}")
    case.validate(state)


def run(cfg, output):
    case: Case = instantiate(cfg.case)
    frames = list(cfg.frames)
    origin = cfg.forecast_origin  # index in frames, zero is the initialization
    if (
        len(frames) < 3
        or frames[0] < 0
        or not all(isinstance(i, int) for i in frames)
        or not np.all(np.diff(frames) > 0)
        or not 1 <= origin < len(frames) - 1
    ):
        raise ValueError("Use increasing frame indices and an interior forecast_origin")
    initial, times, observations, refs = case.load(frames, cfg.obs_seed)
    if len(observations) != len(frames) - 1 or len(refs) != len(observations):
        raise ValueError("One batch and reference required per update")
    check(case, initial, (len(initial), *case.spec.shape))
    np.save(output / "initial.npy", initial)
    for i, obs in enumerate(observations, 1):
        if (
            obs.time != times[frames[i]]
            or obs.values.shape != obs.sigma.shape
            or not np.all(np.isfinite(obs.values))
            or not np.all(np.isfinite(obs.sigma) & (obs.sigma > 0))
        ):
            raise ValueError(f"Invalid observation batch {i}")
        np.savez(output / f"obs_{i}.npz", **vars(obs))

    rows, costs = [], []

    def advance(x, i, label):
        clock = times[frames[i - 1] : frames[i] + 1]
        start = time.perf_counter()
        y = case.forecast(x, clock)
        check(case, y, x.shape)
        costs.append(
            dict(
                label=label,
                frame=frames[i],
                members=len(x),
                seconds=time.perf_counter() - start,
            )
        )
        print(f"{label} frame {frames[i]} in {costs[-1]['seconds']:.2f}s", flush=True)
        return y

    # All ensemble filters receive a copy of the same first forecast.
    first = advance(initial, 1, "shared")
    for name, params in cfg.method.items():
        method: Algorithm = instantiate(params)
        method.initialize(case.spec, cfg.analysis_seed)
        folder = output / name
        folder.mkdir()
        background = (
            first.mean(0, keepdims=True) if getattr(method, "point", False) else first.copy()
        )

        def record(x, i, stage):
            np.save(folder / f"{stage}_{frames[i]}.npy", x)
            lead = times[frames[i]] - times[frames[origin]] if stage == "free" else 0.0
            for metrics in case.score(x, refs[i - 1], observations[i - 1]):
                rows.append(
                    dict(
                        method=name,
                        stage=stage,
                        frame=frames[i],
                        time=times[frames[i]],
                        lead=lead,
                        **metrics,
                    )
                )

        for i, obs in enumerate(observations, 1):
            record(background, i, "background")
            if i == origin + 1:
                # The first free lead is the next background, before its update.
                free = background.copy()
                record(free, i, "free")
            for arr in (obs.values, obs.positions, obs.sigma):
                arr.setflags(write=False)
            start = time.perf_counter()
            if obs.values.size:
                analysis = method.update(
                    background.copy(), obs, lambda x, batch=obs: case.observe(x, batch)
                )
            else:
                analysis = background.copy()
            costs.append(
                dict(
                    label=f"{name}/update",
                    frame=frames[i],
                    members=len(analysis),
                    seconds=time.perf_counter() - start,
                )
            )
            check(case, analysis, background.shape)
            record(analysis, i, "analysis")
            if i < len(observations):
                background = advance(analysis, i + 1, name)
        for i in range(origin + 2, len(frames)):
            free = advance(free, i, name + "/free")
            record(free, i, "free")

    with (output / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output / "timing.json").write_text(json.dumps(costs, indent=2))
    print(f"Saved {len(rows)} metric rows in {output}")


if __name__ == "__main__":
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parent / "conf"), version_base="1.3"
    ):
        config = compose(config_name="config", overrides=sys.argv[1:])
    folder = Path(config.output or datetime.now().strftime("runs/%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, folder / "config.yaml", resolve=True)
    run(config, folder)
