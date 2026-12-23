"""Small intentionally broken plugins exercise the acceptance checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from assimilation_benchmark.check import check_case, check_method, check_sample, main
from assimilation_benchmark.inputs import save_sequence
from assimilation_benchmark.methods import NoDA
from tests.test_benchmark import ClockSolver, Scalar, batch


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.case = Scalar(2)
        self.x = np.arange(3.0)[:, None]
        self.obs = batch(1, 0)
        self.cfg = OmegaConf.create(
            dict(
                method={"m": {"_target_": "assimilation_benchmark.methods.NoDA"}},
                case={},
                task="cycle",
                analysis_seed=9,
                score=True,
                reference=None,
            )
        )

    def method(self):
        check_method(self.cfg, "m", self.case, self.x, self.obs)

    def test_public_demo(self):
        main(["method=[no_da,ai_point,ai_ensemble,ai_samples]"])

    def test_bad_observation_and_score(self):
        with patch.object(Scalar, "observe", return_value=self.x.T):
            with self.assertRaisesRegex(ValueError, "observe"):
                check_case(self.case, self.x, self.obs)
        with patch.object(Scalar, "score", return_value=[{"rmse": np.nan}]):
            with self.assertRaisesRegex(ValueError, "RMSE"):
                check_case(self.case, self.x, self.obs, 0.0)

    def test_mutated_background_and_wrong_output(self):
        def mutate(method, x, obs, observe):
            x.setflags(write=True)
            x[:] = 0
            return x

        with patch.object(NoDA, "update", mutate):
            with self.assertRaisesRegex(AssertionError, "changed the background"):
                self.method()
        for bad in (self.x[:1], self.x * np.nan):
            with patch.object(NoDA, "update", return_value=bad):
                with self.assertRaisesRegex(ValueError, "finite states"):
                    self.method()

    def test_seed_and_restart_must_reproduce_updates(self):
        with patch.object(NoDA, "update", side_effect=[self.x, self.x, self.x + 1]):
            with self.assertRaisesRegex(AssertionError, "same seed"):
                self.method()
        with patch.object(NoDA, "state_dict", return_value={}, create=True):
            with self.assertRaisesRegex(ValueError, "both state_dict"):
                self.method()
        with (
            patch.object(NoDA, "state_dict", return_value={}, create=True),
            patch.object(NoDA, "load_state_dict", create=True),
            patch.object(
                NoDA, "update", side_effect=[self.x, self.x, self.x, self.x + 1]
            ),
        ):
            with self.assertRaisesRegex(AssertionError, "restart changed"):
                self.method()

    def test_prepared_forecast_and_solver_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "input"
            folder.mkdir()
            save_sequence(
                folder,
                {"_target_": "tests.test_benchmark.ClockSolver", "second": 2},
                self.x,
                [self.obs, batch(2, 1)],
                [0.0, 1.0],
                dt=1,
                dataset="test",
                obs_seed=1,
                solver_state={"clock": 3},
            )
            check_sample(self.cfg, folder)
            with patch.object(ClockSolver, "forecast", return_value=self.x[:1]):
                with self.assertRaisesRegex(ValueError, "shape"):
                    check_sample(self.cfg, folder)
            with patch.object(ClockSolver, "state_dict", return_value={"clock": 0}):
                with self.assertRaisesRegex(AssertionError, "restart changed"):
                    check_sample(self.cfg, folder)
            self.cfg.task = "replay"
            self.cfg.score = False
            (Path(tmp) / "input.reference.npz").unlink()
            with patch.object(ClockSolver, "forecast", side_effect=AssertionError):
                check_sample(self.cfg, folder)
