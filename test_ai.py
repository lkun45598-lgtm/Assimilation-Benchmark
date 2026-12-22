"""Public sample, adapter and release checks without a PDE solver."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cases.rbc import RBC
from contracts import Observation
from dataset import select
from examples.learned import StationUpdate, train
from examples.make_demo import make_demo
from inputs import read_inputs
from report import collect, summary, write_rows
from run import run_suite


class TestRelease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        make_demo(self.data)
        with (self.data / "samples.csv").open() as f:
            self.index = list(csv.DictReader(f))

    def suite(self, name):
        folder = self.root / name
        folder.mkdir()
        with initialize_config_dir(
            config_dir=str(Path(__file__).resolve().parent / "conf"), version_base="1.3"
        ):
            cfg = compose(
                config_name="config", overrides=["method=[ai_samples]", "split=example"]
            )
        cfg.suite = str(self.data)
        run_suite(cfg, folder, [])
        return folder

    def test_cli_and_relocated_scoring(self):
        out = self.root / "results"
        subprocess.run(
            [
                sys.executable,
                "run.py",
                f"suite={self.data.as_posix()}",
                "sample=full",
                "split=example",
                "method=[no_da,no_da_point,ai_point,ai_ensemble,ai_samples]",
                f"output={out.as_posix()}",
                "score=false",
            ],
            cwd=Path(__file__).resolve().parent,
            check=True,
        )
        moved = self.data.rename(self.root / "copy")
        result = out / "full"
        rows = collect([result], True, moved / "full", moved / "full.reference.npz")
        self.assertEqual(len(rows), 150)
        actual = {s[1]: s for s in summary(rows) if s[3:6] == ("analysis", "T", "all")}
        self.assertAlmostEqual(actual["ai_samples"][-2], 0.00128539540854036, places=12)
        self.assertEqual(actual["ai_point"][-3], "no_da_point")
        self.assertEqual(actual["ai_ensemble"][-3], "no_da")
        self.assertEqual(actual["ai_samples"][-3], "no_da_point")
        self.assertTrue(all(r["crps"] is None for r in rows if r["members"] == 1))
        self.assertTrue(all(r["sample_id"] == "full" for r in rows))

    def test_order_and_partial_failure(self):
        a = self.suite("a")
        write_rows(self.data / "samples.csv", self.index[::-1])
        b = self.suite("b")
        for sample in ("full", "temperature"):
            path = f"{sample}/ai_samples/analysis_1.npy"
            np.testing.assert_array_equal(np.load(a / path), np.load(b / path))
        (self.data / "temperature.reference.npz").unlink()
        with self.assertRaisesRegex(RuntimeError, "status.csv"):
            self.suite("broken")
        self.assertTrue((self.root / "broken/full/metrics.csv").exists())

    def test_split_ownership(self):
        self.index[0]["split"] = "train"
        write_rows(self.data / "samples.csv", self.index)
        with self.assertRaisesRegex(ValueError, "cross-split trajectory_id"):
            select(self.data, "example")
        self.index[0].update(trajectory_id="another", input_id=self.index[1]["input_id"])
        write_rows(self.data / "samples.csv", self.index)
        with self.assertRaisesRegex(ValueError, "cross-split input_id"):
            select(self.data, "example")

    def test_permuted_and_repeated_readings(self):
        root = self.data / "full"
        meta = OmegaConf.load(root / "experiment.yaml")
        _, (obs,) = read_inputs(root, meta)
        x = np.load(root / "background_1.npy")
        net = StationUpdate(False)
        net.initialize(RBC.spec, 1)
        np.testing.assert_allclose(net.weights, train()["weights"])
        expected = net.update(x, obs, lambda a: RBC.observe(a, obs))
        idx = np.r_[np.arange(len(obs.values))[::-1], 0]
        batch = Observation(
            obs.time,
            obs.values[idx],
            obs.sigma[idx],
            obs.positions[idx],
            tuple(obs.channels[i] for i in idx),
        )
        np.testing.assert_array_equal(RBC.observe(x, batch), RBC.observe(x, obs)[:, idx])
        np.testing.assert_allclose(
            expected, net.update(x, batch, lambda a: RBC.observe(a, batch))
        )
