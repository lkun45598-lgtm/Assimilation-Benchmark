"""Exercise case and method contracts on one prepared sample, without a full run."""

import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

import checkpoint
from inputs import (
    check,
    prepare,
    prepared_case,
    read_inputs,
    read_reference,
    read_solver_state,
    reference_path,
    timed_batch,
)
from run import initialize_method, update


def restartable(plugin):
    save = callable(getattr(plugin, "state_dict", None))
    load = callable(getattr(plugin, "load_state_dict", None))
    if save != load:
        raise ValueError("Implement both state_dict and load_state_dict")
    return save


def check_case(case, first, obs, reference=None):
    restartable(case)
    check(case, first, (len(first), *case.spec.shape))
    if not len(obs.values):
        raise ValueError("Choose a sample with observations at the first update")
    if not set(obs.channels) <= set(case.spec.channels):
        raise ValueError("Observation channels are missing from the case spec")
    expected = (len(first), len(obs.values))
    predicted = case.observe(first, obs)
    if np.shape(predicted) != expected or not np.isfinite(predicted).all():
        raise ValueError(f"observe must return finite predictions of shape {expected}")
    if reference is not None:
        rows = list(case.score(first, reference, obs))
        if not rows or not any(r.get("rmse") is not None for r in rows):
            raise ValueError("score returned no usable RMSE")
        for row in rows:
            error = row["rmse"]
            if error is not None and (not np.isfinite(error) or error < 0):
                raise ValueError("score returned an invalid RMSE")


def check_method(cfg, name, case, first, obs):
    method, policy = initialize_method(cfg, name, case, first)
    x = first.mean(0, keepdims=True) if policy["access"] == "mean" else first

    def apply(plugin, batch):
        view = x.copy()
        result = update(plugin, case, view, batch, policy["samples"])
        np.testing.assert_array_equal(view, x, err_msg="update changed the background")
        return result.copy()

    can_restart = restartable(method)
    initial = apply(method, obs)
    saved = deepcopy(checkpoint.state(method))
    # Change the reading count without changing the order or the noise model.
    shorter = replace(
        obs,
        values=obs.values[::2],
        sigma=obs.sigma[::2],
        positions=obs.positions[::2],
        channels=obs.channels[::2],
    )
    following = apply(method, shorter)
    del method
    repeat, _ = initialize_method(cfg, name, case, first)
    np.testing.assert_array_equal(
        apply(repeat, obs), initial, err_msg="same seed produced different analyses"
    )
    del repeat
    if can_restart:
        restored, _ = initialize_method(cfg, name, case, first)
        checkpoint.restore(restored, saved)
        np.testing.assert_array_equal(
            apply(restored, shorter),
            following,
            err_msg="restart changed the next update",
        )
    print(
        f"PASS {name}: {x.shape} -> {initial.shape}, observations "
        f"{len(obs.values)}/{len(shorter.values)}, restart {'checked' if can_restart else 'n/a'}"
    )


def check_sample(cfg, folder, *, explicit_case=False):
    meta = OmegaConf.load(folder / "experiment.yaml")
    if explicit_case and cfg.case._target_ != meta.case._target_:
        raise ValueError("Requested case does not match prepared inputs")
    settings = prepared_case(folder, meta, cfg.case)
    case = instantiate(settings)
    if meta.get("solver_state"):
        checkpoint.restore(case, read_solver_state(folder))
    times, batches = read_inputs(folder, meta, limit=1)
    obs = timed_batch(batches[0], times, meta.frames, 1)
    first = np.load(folder / f"background_{meta.frames[1]}.npy")
    if len(first) != meta.members or tuple(meta.shape) != case.spec.shape:
        raise ValueError("Prepared state layout differs from the case or ensemble")
    first.setflags(write=False)
    ref = (
        read_reference(cfg.reference or reference_path(folder), meta.input_id)[0]
        if cfg.score
        else None
    )
    check_case(case, first, obs, ref)
    print(
        f"PASS {settings._target_}: state, observations, score {'checked' if cfg.score else 'skipped'}"
    )
    for name in cfg.method:
        try:
            check_method(cfg, name, case, first, obs)
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc

    if len(meta.frames) < 3 or cfg.task == "replay":
        print("SKIP forecast (need two update times and task=cycle)")
        return
    interval = times[meta.frames[1] : meta.frames[2] + 1]
    saved = deepcopy(checkpoint.state(case))
    predicted = case.forecast(first.copy(), interval)
    check(case, predicted, first.shape)
    if restartable(case):
        restored = instantiate(settings)
        checkpoint.restore(restored, saved)
        np.testing.assert_array_equal(
            restored.forecast(first.copy(), interval),
            predicted,
            err_msg="restart changed the forecast",
        )
    print(f"PASS forecast: frames {meta.frames[1]} -> {meta.frames[2]}")


def main(args):
    with initialize_config_dir(
        config_dir=str(Path(__file__).parent.resolve() / "conf"), version_base="1.3"
    ):
        cfg = compose(config_name="config", overrides=args)
    keys = {a.split("=", 1)[0] for a in args}
    if cfg.suite or cfg.resume or cfg.task not in ("replay", "cycle"):
        raise ValueError(
            "Check a single sample with inputs=<folder> and task=cycle or replay"
        )
    if cfg.inputs:
        check_sample(cfg, Path(cfg.inputs), explicit_case="case" in keys)
        return
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "sample"
        if (
            "case" in keys
            or "frames" in keys
            or any(k.startswith("case.") for k in keys)
        ):
            folder.mkdir()
            prepare(cfg, instantiate(cfg.case), folder, reference_path(folder), [])
        else:
            from examples.make_demo import make_demo

            make_demo(folder)
            folder = folder / "full"
        check_sample(cfg, folder)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as exc:
        sys.exit(f"FAIL {exc}")
