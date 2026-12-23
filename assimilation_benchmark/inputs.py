"""Prepare once. Only the evaluator needs the separate reference archive."""

import json
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from assimilation_benchmark import checkpoint
from assimilation_benchmark.contracts import Observation


def check(case, state, shape):
    if (
        state.shape != shape
        or not len(state)
        or state.dtype.kind != "f"
        or not np.isfinite(state).all()
    ):
        raise ValueError(f"Expected finite states with shape {shape}, got {state.shape}")
    case.validate(state)


def validate_batch(obs, time):
    n = len(obs.values)
    if (
        obs.time != time
        or obs.values.shape != (n,)
        or obs.sigma.shape != (n,)
        or len(obs.channels) != n
        or obs.positions.ndim != 2
        or len(obs.positions) != n
        or not np.isfinite(obs.positions).all()
        or not np.isfinite(obs.values).all()
        or not np.all(np.isfinite(obs.sigma) & (obs.sigma > 0))
    ):
        raise ValueError(f"Invalid observation batch at {time}")
    for arr in (obs.values, obs.positions, obs.sigma):
        arr.setflags(write=False)


def prepare(cfg, case, folder, reference, costs):
    frames = list(cfg.frames)
    if (
        len(frames) < 2
        or not all(isinstance(i, int) for i in frames)
        or frames[0] < 0
        or not np.all(np.diff(frames) > 0)
    ):
        raise ValueError("Use increasing nonnegative frame indices")
    initial, times, observations, refs = case.load(frames, cfg.obs_seed)
    return save_inputs(
        cfg, case, folder, reference, initial, times, observations, refs, costs=costs
    )


def file_options(folder, files):
    return {key: str((folder / path).resolve()) for key, path in files.items()}


def save_sequence(
    folder,
    case,
    first,
    observations,
    refs,
    *,
    dt,
    dataset,
    obs_seed,
    files=None,
    solver_state=None,
):
    """Import a sequence whose first background is already at observation time."""
    if not observations or dt <= 0:
        raise ValueError("Expected observations and a positive first interval")
    times = np.array([observations[0].time - dt, *(o.time for o in observations)])
    cfg = OmegaConf.create(
        dict(case=case, dataset=dataset, obs_seed=obs_seed, frames=list(range(len(times))))
    )
    return save_inputs(
        cfg,
        instantiate(cfg.case, **file_options(folder, files or {})),
        folder,
        reference_path(folder),
        first,
        times,
        observations,
        refs,
        first=first,
        files=files,
        solver_state=solver_state,
    )


def save_solver_state(folder, state):
    """Keep prepared inputs pickle-free, including array-valued solver history."""
    arrays = {k: v for k, v in state.items() if isinstance(v, np.ndarray)}
    if any(v.dtype.hasobject for v in arrays.values()):
        raise TypeError("Solver state arrays must not contain Python objects")
    values = {k: v for k, v in state.items() if k not in arrays}
    np.savez(
        folder / "solver_state.npz",
        *arrays.values(),
        keys=list(arrays),
        values=json.dumps(values),
    )


def read_solver_state(folder):
    with np.load(folder / "solver_state.npz") as data:
        state = json.loads(data["values"].item())
        state.update({k: data[f"arr_{i}"] for i, k in enumerate(data["keys"].tolist())})
        return state


def save_inputs(
    cfg,
    case,
    folder,
    reference,
    initial,
    times,
    observations,
    refs,
    first=None,
    input_id=None,
    costs=None,
    files=None,
    solver_state=None,
):
    frames = list(cfg.frames)
    if len(observations) != len(frames) - 1 or len(refs) != len(observations):
        raise ValueError("One batch and reference required per update")
    times = np.asarray(times[: frames[-1] + 1])
    if len(times) != frames[-1] + 1 or not np.all(np.diff(times) > 0):
        raise ValueError("Incomplete or unordered forecast clock")
    check(case, initial, (len(initial), *case.spec.shape))
    np.save(folder / "initial.npy", initial)
    np.save(folder / "clock.npy", times)
    for i, obs in enumerate(observations, 1):
        validate_batch(obs, times[frames[i]])
        np.savez(
            folder / f"obs_{i}.npz",
            time=obs.time,
            values=obs.values,
            sigma=obs.sigma,
            positions=obs.positions,
            channels=obs.channels,
        )

    first_supplied = first is not None
    if first is None:
        if costs is None:
            costs = []
        first = advance(case, initial, times, frames[0], frames[1], "shared", costs)
        solver_state = checkpoint.state(case)
    else:
        check(case, first, initial.shape)
    np.save(folder / f"background_{frames[1]}.npy", first)
    # Keep source paths and machine-specific settings out of the public input.
    settings = OmegaConf.to_container(cfg.case, resolve=True)
    runtime = list(getattr(case, "runtime_keys", ()))
    sources = list(getattr(case, "source_keys", ()))
    for key in sources + runtime:
        settings[key] = None
    spec = case.spec
    meta = dict(
        input_id=input_id
        or folder.name + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        case=settings,
        dataset=cfg.get("dataset"),
        versions={"numpy": np.__version__, "dapper": version("dapper")},
        runtime_keys=runtime,
        files=files or {},
        frames=frames,
        obs_seed=cfg.obs_seed,
        members=len(initial),
        first_background="provided" if first_supplied else "advanced",
        background_frame=frames[1],
        observation_error="diagonal_sigma",
        **getattr(case, "input_metadata", {}),
        state=list(spec.state),
        shape=list(spec.shape),
        axes=list(spec.axes),
        time_unit=spec.time_unit,
        channels=list(spec.channels),
        observed=list(dict.fromkeys(c for obs in observations for c in obs.channels)),
        targets=list(spec.targets),
        coordinates=[list(axis) for axis in spec.coordinates],
        coordinate_system=spec.coordinate_system,
        boundaries=list(spec.boundaries),
        units=dict(spec.units),
        parameters=dict(spec.parameters),
    )
    if solver_state is not None:
        save_solver_state(folder, solver_state)
        meta["solver_state"] = True
    reference.parent.mkdir(parents=True, exist_ok=True)
    with reference.open("xb") as f:
        np.savez(f, input_id=meta["input_id"], fields=np.asarray(refs))
    OmegaConf.save(OmegaConf.create(meta), folder / "experiment.yaml")
    return times, observations, first, meta["input_id"]


def prepared_case(folder, meta, options):
    """Keep packaged solver files relocatable and machine settings local."""
    settings = meta.case.copy()
    for key in meta.runtime_keys:
        if key in options:
            settings[key] = options[key]
        else:
            del settings[key]  # use the plugin constructor's default
    settings.update(file_options(folder, meta.get("files", {})))
    return settings


def timed_batch(obs, times, frames, i):
    return replace(obs, dt=float(times[frames[i]] - times[frames[i - 1]]))


def read_inputs(folder, meta, *, limit=None):
    times = np.load(folder / "clock.npy")
    frames = meta.frames
    if len(times) != frames[-1] + 1 or not np.all(np.diff(times) > 0):
        raise ValueError("Incomplete or unordered forecast clock")
    batches = []
    for i, frame in enumerate(frames[1:][:limit], 1):
        with np.load(folder / f"obs_{i}.npz") as z:
            obs = Observation(
                float(z["time"]),
                z["values"],
                z["sigma"],
                z["positions"],
                tuple(z["channels"].tolist()),
            )
        validate_batch(obs, times[frame])
        batches.append(obs)
    return times, batches


def read_reference(path, input_id):
    with np.load(path) as z:
        if z["input_id"].item() != input_id:
            raise ValueError("Reference and inputs belong to different experiments")
        return z["fields"]


def advance(case, x, times, start, end, label, costs):
    tick = perf_counter()
    y = case.forecast(x, times[start : end + 1])
    check(case, y, x.shape)
    seconds = perf_counter() - tick
    costs.append(dict(label=label, frame=end, members=len(x), seconds=seconds))
    print(f"{label} frame {end} in {seconds:.2f}s", flush=True)
    return y


def reference_path(folder):
    return folder.with_name(folder.name + ".reference.npz")
