"""Generate two public, analytic single-update samples. No integration required."""

import argparse
from pathlib import Path

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf

from assimilation_benchmark.config import CONF
from assimilation_benchmark.inputs import reference_path, save_inputs
from assimilation_benchmark.report import write_rows


def make_demo(root):
    root.mkdir(parents=True)
    release = dict(
        name="station-demo",
        version="1",
        system="analytic-rbc",
        metrics_version="1",
        scenarios={"full": "Fixed T, u, w stations", "temperature": "Fixed T stations"},
        grids=dict(truth=[64, 64], forecast=[64, 64], evaluation=[64, 64]),
        split_policy="One analytic example, no training split",
        license="MIT",
        source="Analytic periodic fields from examples.make_demo, no PDE integration",
    )
    OmegaConf.save(OmegaConf.create(release), root / "dataset.yaml")
    rows = []
    settings = OmegaConf.load(CONF / "case/rbc.yaml")
    settings.background_times = []
    for key, channels, seed in [
        ("full", ["T", "u", "w"], 101),
        ("temperature", ["T"], 102),
    ]:
        settings.channels = channels
        case = instantiate(settings)
        case.input_metadata = dict(
            background_source="analytic perturbations",
            observation_operator="point samples",
            reference_space="analytic T, u, w",
        )
        rng = np.random.default_rng(seed)
        x, z = np.meshgrid(*case.spec.coordinates, indexing="ij")
        mode = np.sin(2 * np.pi * x) * np.cos(2 * np.pi * z)
        truth = np.stack([0.02 * mode, 0.12 * mode])
        background = (
            truth
            + rng.normal(size=(8, 2, 1, 1))
            * np.array([0.005, 0.05])[:, None, None]
            * mode
        )
        fields = case.spec.local_grid.fields(truth[None])[0]
        i, j = np.rint(case.sites.T * 64).astype(int)
        obs = case.station_batch(1, fields[:, i, j].T, rng)
        folder = root / key
        folder.mkdir()
        cfg = OmegaConf.create(dict(case=settings, frames=[0, 1], obs_seed=seed))
        input_id = f"station-demo-v1-{key}"
        save_inputs(
            cfg,
            case,
            folder,
            reference_path(folder),
            background,
            np.arange(2),
            [obs],
            [fields],
            background,
            input_id,
        )
        rows.append(
            dict(
                sample_id=key,
                split="example",
                trajectory_id="analytic",
                scenario=key,
                task="replay",
                forecast_origin="",
                input_id=input_id,
                inputs=key,
                reference=reference_path(folder).name,
            )
        )
    write_rows(root / "samples.csv", rows)


def main(argv):
    parser = argparse.ArgumentParser(
        prog="assimilation-benchmark demo", description=__doc__
    )
    parser.add_argument("root", type=Path)
    make_demo(parser.parse_args(argv).root)
