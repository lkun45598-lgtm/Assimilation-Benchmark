"""Public sample, adapter and release checks without a PDE solver."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from assimilation_benchmark.cases.rbc import RBC
from assimilation_benchmark.config import compose_config, load_saved
from assimilation_benchmark.contracts import Observation
from assimilation_benchmark.dataset import select
from assimilation_benchmark.examples.learned import StationUpdate, train
from assimilation_benchmark.examples.make_demo import make_demo
from assimilation_benchmark.inputs import read_inputs
from assimilation_benchmark.report import collect, summary, write_rows
from assimilation_benchmark.run import run_suite
from assimilation_benchmark.suite_report import read_csv, report


class TestRelease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        make_demo(self.data)
        with (self.data / "samples.csv").open() as f:
            self.index = list(csv.DictReader(f))

    def suite(self, name, method="ai_samples"):
        folder = self.root / name
        folder.mkdir()
        cfg = compose_config([f"method=[{method}]", "split=example"])
        cfg.suite = str(self.data)
        run_suite(cfg, folder, [])
        return folder

    def test_old_targets_in_prepared_inputs_and_runs(self):
        meta = self.data / "full" / "experiment.yaml"
        old = meta.read_text().replace("assimilation_benchmark.cases.", "cases.")
        meta.write_text(old)
        result = self.suite("results") / "full"
        config = result / "config.yaml"
        cfg = OmegaConf.load(config)
        cfg.case._target_ = "cases.rbc.RBC"
        cfg.method.ai_samples._target_ = "examples.learned.StationUpdate"
        OmegaConf.save(cfg, config)
        self.assertEqual(
            load_saved(config).method.ai_samples._target_,
            "assimilation_benchmark.examples.learned.StationUpdate",
        )
        self.assertTrue(collect([result], rescore=True))
        self.assertEqual(meta.read_text(), old)
        self.assertEqual(OmegaConf.load(config).case._target_, "cases.rbc.RBC")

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
            cwd=Path(__file__).resolve().parents[1],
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
        report([a, self.root / "broken"], self.root / "failures", "rmse")
        counts = read_csv(self.root / "failures/coverage.csv")
        self.assertEqual(sum(int(r["completed"]) for r in counts), 1)
        self.assertIn(
            "failed", {r["status"] for r in read_csv(self.root / "failures/jobs.csv")}
        )

    def test_split_ownership(self):
        self.index[0]["split"] = "train"
        write_rows(self.data / "samples.csv", self.index)
        with self.assertRaisesRegex(ValueError, "cross-split trajectory_id"):
            select(self.data, "example")
        self.index[0].update(
            trajectory_id="another", input_id=self.index[1]["input_id"]
        )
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
        np.testing.assert_array_equal(
            RBC.observe(x, batch), RBC.observe(x, obs)[:, idx]
        )
        np.testing.assert_allclose(
            expected, net.update(x, batch, lambda a: RBC.observe(a, batch))
        )

    def test_calibration_and_paired_suite(self):
        path = self.data / "dataset.yaml"
        release = OmegaConf.load(path)
        release.calibration = dict(split="test", source="demo", scales={"T": 2}, tau=4)
        OmegaConf.save(release, path)
        with self.assertRaisesRegex(ValueError, "Calibration"):
            select(self.data, "example")
        release.calibration.split = "independent"
        OmegaConf.save(release, path)
        a, b = self.suite("a", "no_da_point"), self.suite("b")
        scores = read_csv(b / "temperature/ai_samples/metrics.csv")
        row = next(
            r
            for r in scores
            if r["stage"] == "analysis" and r["channel"] == "T" and r["region"] == "all"
        )
        self.assertEqual(float(row["nrmse"]), float(row["rmse"]) / 2)
        self.assertEqual(float(row["dt_over_tau"]), 0.25)
        self.assertEqual(row["n_sites"], "16")
        self.assertTrue(row["update_pct"])
        dest = self.root / "report"
        report([a, b], dest, "rmse")
        self.assertEqual(len(read_csv(dest / "coverage.csv")), 4)
        rows = read_csv(dest / "summary.csv")
        self.assertEqual({r["baseline_method"] for r in rows}, {"no_da_point"})
        self.assertEqual({r["scenario"] for r in rows}, {"full", "temperature"})
        (a / "temperature/no_da_point/timing.json").unlink()
        report([a, b], self.root / "partial", "rmse")
        self.assertIn(
            "incomplete",
            {r["status"] for r in read_csv(self.root / "partial/jobs.csv")},
        )
        release.version = "other"
        OmegaConf.save(release, a / "dataset.yaml")
        with self.assertRaisesRegex(ValueError, "release"):
            report([a, b], self.root / "mixed", "rmse")

    def test_shared_parent_cannot_cross_splits(self):
        for r in self.index:
            r.update(parent_id="same", trajectory_id=r["sample_id"])
        self.index[1]["split"] = "test"
        write_rows(self.data / "samples.csv", self.index)
        with self.assertRaisesRegex(ValueError, "parent_id"):
            select(self.data, "example")
