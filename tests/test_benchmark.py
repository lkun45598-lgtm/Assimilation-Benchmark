"""Small numerical and integration tests. No RBC archives or Dedalus required."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from assimilation_benchmark.contracts import Observation, Spec
from assimilation_benchmark.inputs import (
    read_solver_state,
    save_sequence,
    save_solver_state,
)
from assimilation_benchmark.methods import DapperUpdate
from assimilation_benchmark.report import collect, summary, write_rows
from assimilation_benchmark.run import resume, run, run_suite
from assimilation_benchmark.suite_report import read_suites


def batch(t, value):
    return Observation(
        t, np.array([float(value)]), np.array([0.5]), np.zeros((1, 1)), ("x",)
    )


class Scalar:
    """Second case exercising the public interface on a one-variable system."""

    spec = Spec(("x",), (), (1,), ("x",), "step")

    def __init__(self, second):
        self.second = second

    def load(self, frames, seed):
        samples = np.array([[-1.0], [0.0], [1.0]])
        obs = [batch(1, 1), batch(2, self.second), batch(3, 1)]
        return samples, np.arange(4), obs, [1.0, 1.0, 1.0]

    def forecast(self, states, times):
        return states * 0.9

    def observe(self, states, obs):
        return states

    def validate(self, states):
        pass

    def score(self, states, reference, obs):
        yield {"rmse": abs(states.mean() - reference)}


class ClockSolver(Scalar):
    def __init__(self, second):
        super().__init__(second)
        self.clock = 0

    def forecast(self, states, times):
        self.clock += 1
        return states + self.clock

    def state_dict(self):
        return {"clock": self.clock}

    def load_state_dict(self, state):
        self.clock = state["clock"]


class PackagedSolver(Scalar):
    def __init__(self, parameter):
        self.parameter = parameter

    def forecast(self, states, times):
        return states + float(Path(self.parameter).read_text()) * (times[-1] - times[0])


class PointExample:
    """Exercises the single-state interface used by deterministic regressors."""

    point = True

    def initialize(self, spec, seed):
        pass

    def update(self, background, obs, observe):
        return background + 0.5 * (obs.values - observe(background))


class Draws:
    point = True
    samples = 2

    def __init__(self, propagation):
        self.propagation = propagation

    def initialize(self, spec, seed):
        pass

    def update(self, background, obs, observe):
        if obs.dt != 1 or background.flags.writeable or len(background) != 1:
            raise AssertionError("Invalid plugin input")
        return background + np.array([[-1.0], [1.0]])


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def trial(self, name, **options):
        cfg = dict(
            frames=[0, 1, 2, 3],
            forecast_origin=1,
            obs_seed=17,
            analysis_seed=19,
            case={"_target_": "tests.test_benchmark.Scalar", "second": 2},
            method={
                "no_da": {"_target_": "assimilation_benchmark.methods.NoDA"},
                "enkf": {
                    "_target_": "assimilation_benchmark.methods.DapperUpdate",
                    "variant": "PertObs",
                },
            },
        )
        folder = self.root / name
        folder.mkdir()
        run(OmegaConf.create({**cfg, **options}), folder)
        return folder

    def test_prepared_independent_run_and_rescore(self):
        data = self.trial("data", action="prepare")
        with patch.object(
            Scalar, "load", side_effect=AssertionError("No archive reads")
        ):
            group = self.trial("group", inputs=str(data))
            single = self.trial(
                "single",
                inputs=str(data),
                score=False,
                method={
                    "enkf": {
                        "_target_": "assimilation_benchmark.methods.DapperUpdate",
                        "variant": "PertObs",
                    }
                },
            )
        self.assertFalse((single / "metrics.csv").exists())
        with self.assertRaisesRegex(ValueError, "--rescore"):
            collect([single])
        for path in (group / "enkf").glob("*.npy"):
            np.testing.assert_array_equal(
                np.load(path), np.load(single / "enkf" / path.name)
            )
        collect([single], rescore=True)
        self.assertEqual(
            (group / "enkf/metrics.csv").read_bytes(),
            (single / "metrics.csv").read_bytes(),
        )
        self.assertEqual(len(collect([group, single])), 24)
        other = self.trial("other", obs_seed=18)
        with self.assertRaisesRegex(ValueError, "Different inputs"):
            collect([group, other])
        with self.assertRaisesRegex(ValueError, "Reference"):
            collect([single], rescore=True, reference=self.root / "other.reference.npz")

    def test_isolated_solver_across_methods_and_free_branch(self):
        case = {"_target_": "tests.test_benchmark.ClockSolver", "second": 2}
        methods = {
            name: {"_target_": "assimilation_benchmark.methods.NoDA"}
            for name in ("a", "b")
        }
        prepared = self.trial("shared", case=case, action="prepare")
        direct = self.trial("ab", case=case, method=methods)
        reused = self.trial(
            "ba", inputs=str(prepared), method=dict(reversed(methods.items()))
        )
        for folder in (direct, reused):
            for name in methods:
                root = folder / name
                initial = np.load(prepared / "initial.npy")
                for frame, total in ((1, 1), (2, 3), (3, 6)):
                    np.testing.assert_array_equal(
                        np.load(root / f"analysis_{frame}.npy"), initial + total
                    )
                np.testing.assert_array_equal(np.load(root / "free_3.npy"), initial + 6)

    def test_public_solver_state(self):
        state = {"clock": 2, "rng": {"seed": 7}, "history": np.arange(3)}
        save_solver_state(self.root, state)
        loaded = read_solver_state(self.root)
        np.testing.assert_equal(loaded, state)
        loaded["history"][0] = -1
        np.testing.assert_equal(read_solver_state(self.root), state)

    def test_import_sequence_and_move_solver_files(self):
        source = self.root / "prepared"
        source.mkdir()
        (source / "factor").write_text("2")
        save_sequence(
            source,
            {"_target_": "tests.test_benchmark.PackagedSolver"},
            np.ones((2, 1)),
            [batch(0, 1), batch(3, 2), batch(8, 3)],
            [1.0, 2.0, 3.0],
            dt=2,
            dataset="external",
            obs_seed=42,
            files={"parameter": "factor"},
        )
        target = self.root / "moved"
        target.mkdir()
        moved = source.rename(target / source.name)
        ref = self.root / "prepared.reference.npz"
        ref.rename(target / ref.name)
        np.testing.assert_array_equal(np.load(moved / "clock.npy"), [-2, 0, 3, 8])
        out = self.trial(
            "case",
            inputs=str(moved),
            method={"no_da": {"_target_": "assimilation_benchmark.methods.NoDA"}},
        )
        np.testing.assert_array_equal(
            np.load(out / "no_da/analysis_3.npy"), np.full((2, 1), 17.0)
        )

    def test_resume_restores_solver_rng_and_completed_methods(self):
        case = {"_target_": "tests.test_benchmark.ClockSolver", "second": 2}
        inputs = str(self.trial("shared", case=case, action="prepare"))
        full = self.trial("full", inputs=inputs)
        original = DapperUpdate.update

        def interrupt(method, background, obs, observe):
            result = original(method, background, obs, observe)
            if obs.time == 3:
                raise KeyboardInterrupt
            return result

        folder = self.root / "stopped"
        with (
            patch.object(DapperUpdate, "update", interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.trial("stopped", inputs=inputs, checkpoint=True)
        paths = [folder / "enkf/analysis_2.npy", folder / "no_da/analysis_3.npy"]
        stamps = [p.stat().st_mtime_ns for p in paths]
        resume(folder)
        self.assertEqual(stamps, [p.stat().st_mtime_ns for p in paths])
        for p in full.glob("*/*.npy"):
            np.testing.assert_array_equal(
                np.load(p), np.load(folder / p.relative_to(full))
            )
        self.assertEqual(
            (full / "metrics.csv").read_bytes(), (folder / "metrics.csv").read_bytes()
        )
        costs = json.loads((folder / "enkf/timing.json").read_text())
        self.assertEqual([c["seed"] for c in costs if "seed" in c], [19, 20, 21])
        self.assertFalse((folder / "enkf/failure.json").exists())
        with self.assertRaisesRegex(ValueError, "checkpoint=true"):
            resume(full)

    def test_summary_keeps_free_leads_and_runs_separate(self):
        run = self.trial("results")
        rows = collect([run])
        stats = summary(rows)
        forecasts = [s for s in stats if s[1:3] == ("enkf", "T3")]
        self.assertEqual({float(s[6]) for s in forecasts}, {1, 2})
        self.assertEqual([s[7] for s in forecasts], [1, 1])
        for row in forecasts:
            self.assertAlmostEqual(row[-1], 100 * (1 - row[-2]))
        self.assertTrue(
            all(
                s[-1] is None
                for s in summary([r for r in rows if r["method"] == "enkf"])
            )
        )

    def test_interrupted_cycle_prefix_is_read_only(self):
        folder = self.trial("interrupted")
        table = (folder / "metrics.csv").read_bytes()
        dest = folder / "enkf"
        (dest / "timing.json").unlink()
        (dest / "analysis_3.npy").unlink()
        (dest / "metrics.csv").unlink()
        self.assertEqual({r["method"] for r in collect([folder])}, {"no_da"})
        rows = collect([folder], through=2)
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["task"] for r in rows}, {"T2"})
        self.assertEqual({r["frame"] for r in rows}, {1, 2})
        self.assertEqual((folder / "metrics.csv").read_bytes(), table)
        self.assertFalse((dest / "metrics.csv").exists())
        with self.assertRaisesRegex(FileNotFoundError, "analysis_3"):
            collect([folder], through=3)
        with self.assertRaisesRegex(ValueError, "scheduled"):
            collect([folder], through=0)

    def test_metric_requires_matching_frames_for_gain(self):
        rows = [
            dict(run="r", method="control", control=True, frame=1, rmse=1, crps=2),
            dict(run="r", method="control", control=True, frame=2, rmse=9, crps=None),
            dict(run="r", method="ai", frame=1, rmse=1, crps=1),
        ]
        self.assertIsNone(summary(rows)[-1][-1])
        self.assertEqual(summary(rows, "crps")[-1][-1], 50)
        rows[-1]["crps_estimator"] = "fair"
        self.assertIsNone(summary(rows, "crps")[-1][-1])
        rows[-1].pop("crps_estimator")
        rows[-1]["frame"] = 2
        self.assertIsNone(summary(rows, "crps")[-1][-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summary(rows + rows)

    def test_single_update_without_forecast(self):
        source = self.trial("source")
        with patch.object(
            Scalar, "forecast", side_effect=AssertionError("Unexpected forecast")
        ):
            replay = self.trial(
                "replay",
                inputs=str(source),
                task="replay",
                frame=2,
                background_run=str(source / "no_da"),
            )
        rows = collect([replay])
        self.assertEqual({(r["frame"], r["task"]) for r in rows}, {("2", "T1")})
        np.testing.assert_array_equal(
            np.load(replay / "enkf/background_2.npy"),
            np.load(source / "no_da/background_2.npy"),
        )
        copy = shutil.copytree(source, self.root / "copy")
        shutil.copy(
            self.root / "source.reference.npz", self.root / "copy.reference.npz"
        )
        second = self.trial(
            "relocated",
            inputs=str(copy),
            task="replay",
            frame=2,
            background_run=str(copy / "no_da"),
        )
        self.assertEqual(len(collect([replay, second])), 8)

    def test_suite_replay_uses_indexed_background_and_checks_source(self):
        source = self.trial("source")
        cfg = OmegaConf.load(source / "config.yaml")
        cfg.update(suite=str(self.root), split="test", sample=None)
        OmegaConf.save({"name": "scalar", "version": "1"}, self.root / "dataset.yaml")
        item = dict(
            sample_id="late",
            trajectory_id="s",
            split="test",
            scenario="x",
            task="replay",
            forecast_origin="",
            input_id=cfg.input_id,
            inputs="source",
            reference="source.reference.npz",
            frame=2,
            background_run="source/no_da",
        )

        def suite(name):
            out = self.root / name
            out.mkdir()
            write_rows(self.root / "samples.csv", [item])
            run_suite(cfg, out, [])
            return out

        with patch.object(Scalar, "forecast", side_effect=AssertionError("forecast")):
            a = suite("indexed")
            _, rows = read_suites([a])
            self.assertEqual({r["frame"] for r in rows}, {"2"})
            np.testing.assert_array_equal(
                np.load(a / "late/enkf/background_2.npy"),
                np.load(source / "no_da/background_2.npy"),
            )
            item["background_run"] = "source/enkf"
            b = suite("different")
            with self.assertRaisesRegex(ValueError, "background"):
                read_suites([a, b])
            item.update(frame="", background_run="")
            cfg.update(sample="late", frame=2, background_run=str(source / "no_da"))
            c = suite("selected")
            self.assertEqual(len(read_suites([a, c])[1]), 8)

    def test_nonlinear_propagation_and_matching_controls(self):
        methods = {
            "no_da": {"_target_": "assimilation_benchmark.methods.NoDA"},
            "point": {"_target_": "assimilation_benchmark.methods.NoDA", "point": True},
            "mean": {"_target_": "tests.test_benchmark.Draws", "propagation": "mean"},
            "members": {
                "_target_": "tests.test_benchmark.Draws",
                "propagation": "members",
            },
        }
        with patch.object(Scalar, "forecast", lambda self, x, t: x**2):
            folder = self.trial("nonlinear", method=methods)

        def state(name):
            return np.load(folder / (name + ".npy"))

        self.assertAlmostEqual(state("point/free_2").item(), 4 / 9)
        self.assertAlmostEqual(state("no_da/free_2").mean(), 2 / 3)
        self.assertAlmostEqual(state("mean/free_2").item(), 4 / 9)
        self.assertAlmostEqual(state("members/free_2").mean(), 4 / 9 + 1)
        self.assertAlmostEqual(state("members/background_2").item(), 4 / 9 + 1)
        scores = summary(collect([folder]))
        self.assertTrue(all(s[-1] is None for s in scores if s[1] == "members"))
        self.assertTrue(all(s[-3] == "point" for s in scores if s[1] == "mean"))

    def test_wrong_sample_count(self):
        with (
            patch("tests.test_benchmark.Draws.samples", 3),
            self.assertRaisesRegex(ValueError, "shape"),
        ):
            self.trial(
                "wrong",
                method={
                    "bad": {
                        "_target_": "tests.test_benchmark.Draws",
                        "propagation": "mean",
                    }
                },
            )

    def test_empty_batch_and_no_free_forecast(self):
        load = Scalar.load

        def gap(case, frames, seed):
            x, t, obs, y = load(case, frames, seed)
            obs[1] = Observation(2, np.empty(0), np.empty(0), np.empty((0, 1)), ())
            return x, t, obs, y

        with patch.object(Scalar, "load", gap):
            root = self.trial("gap", forecast_origin=None)
            samples = self.trial(
                "samples",
                method={
                    "draws": {
                        "_target_": "tests.test_benchmark.Draws",
                        "propagation": "members",
                    }
                },
            )
        np.testing.assert_array_equal(
            np.load(samples / "draws/analysis_2.npy"),
            np.load(samples / "draws/free_2.npy"),
        )
        self.assertEqual(np.load(samples / "draws/background_2.npy").shape, (1, 1))
        np.testing.assert_array_equal(
            np.load(root / "enkf/background_2.npy"),
            np.load(root / "enkf/analysis_2.npy"),
        )
        self.assertFalse(list(root.glob("*/free_*.npy")))

    def test_failure_preserves_previous_method(self):
        with patch.object(DapperUpdate, "update", side_effect=RuntimeError("example")):
            with self.assertRaisesRegex(RuntimeError, "example"):
                self.trial("failed")
        root = self.root / "failed"
        failure = json.loads((root / "enkf/failure.json").read_text())
        self.assertEqual((failure["frame"], failure["stage"]), (1, "update"))
        self.assertEqual({r["method"] for r in collect([root])}, {"no_da"})

    def test_failure_does_not_skip_later_method_or_swallow_interrupt(self):
        methods = {
            "bad": {
                "_target_": "assimilation_benchmark.methods.DapperLETKF",
                "cutoff": 0,
            },
            "next": {"_target_": "assimilation_benchmark.methods.NoDA"},
        }
        with self.assertRaisesRegex(RuntimeError, "bad"):
            self.trial("failed_first", method=methods)
        root = self.root / "failed_first"
        self.assertEqual({r["method"] for r in collect([root])}, {"next"})
        self.assertEqual(
            json.loads((root / "bad/failure.json").read_text())["stage"], "initialize"
        )
        with (
            patch(
                "assimilation_benchmark.methods.NoDA.update",
                side_effect=KeyboardInterrupt,
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.trial("cancel")
        self.assertFalse((self.root / "cancel/enkf").exists())

    def test_etkf_scalar_posterior(self):
        model = DapperUpdate("Sqrt")
        model.initialize(Scalar.spec, 12)
        post = model.update(np.array([[-1.0], [0.0], [1.0]]), batch(1, 2), lambda x: x)
        # Prior variance 1 and error variance 0.25 give K=0.8.
        self.assertAlmostEqual(post.mean(), 1.6)
        self.assertAlmostEqual(post.var(ddof=1), 0.2)

    def test_cycling_and_free(self):
        def trial(name, y):
            folder = self.trial(
                name,
                case={"_target_": "tests.test_benchmark.Scalar", "second": y},
                method={
                    "no_da": {"_target_": "assimilation_benchmark.methods.NoDA"},
                    "enkf": {
                        "_target_": "assimilation_benchmark.methods.DapperUpdate",
                        "variant": "PertObs",
                    },
                    "point": {"_target_": "tests.test_benchmark.PointExample"},
                },
            )
            return lambda path: np.load(folder / (path + ".npy"))

        a, b = trial("a", 2), trial("b", 8)
        np.testing.assert_array_equal(a("enkf/analysis_1"), b("enkf/analysis_1"))
        np.testing.assert_array_equal(a("enkf/free_3"), b("enkf/free_3"))
        self.assertFalse(np.allclose(a("enkf/background_3"), b("enkf/background_3")))
        np.testing.assert_array_equal(a("no_da/free_3"), a("no_da/analysis_3"))
        np.testing.assert_allclose(a("enkf/background_2"), 0.9 * a("enkf/analysis_1"))
        self.assertEqual(a("point/analysis_1").shape, (1, 1))
        self.assertAlmostEqual(a("point/free_3").item(), 0.5 * 0.9**2)


if __name__ == "__main__":
    unittest.main()
