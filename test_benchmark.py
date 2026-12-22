"""Small numerical and integration tests. No RBC archives or Dedalus required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from contracts import Observation, Spec
from methods import DapperUpdate
from omegaconf import OmegaConf
from rbc import RBC
from run import run


def batch(t, value):
    return Observation(t, np.array([float(value)]), np.array([0.5]), np.zeros((1, 1)), ("x",))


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


class PointExample:
    """Exercises the single-state interface used by deterministic regressors."""

    point = True

    def initialize(self, spec, seed):
        pass

    def update(self, background, obs, observe):
        return background + 0.5 * (obs.values - observe(background))


class TestBenchmark(unittest.TestCase):
    def test_etkf_scalar_posterior(self):
        model = DapperUpdate("Sqrt")
        model.initialize(Scalar.spec, 12)
        post = model.update(np.array([[-1.0], [0.0], [1.0]]), batch(1, 2), lambda x: x)
        # Prior variance 1 and error variance 0.25 give K=0.8.
        self.assertAlmostEqual(post.mean(), 1.6)
        self.assertAlmostEqual(post.var(ddof=1), 0.2)

    def test_cycling_and_free(self):
        def trial(root, y):
            cfg = OmegaConf.create(
                dict(
                    frames=[0, 1, 2, 3],
                    forecast_origin=1,
                    obs_seed=17,
                    analysis_seed=19,
                    case={"_target_": "test_benchmark.Scalar", "second": y},
                    method={
                        "no_da": {"_target_": "methods.NoDA"},
                        "enkf": {"_target_": "methods.DapperUpdate", "variant": "PertObs"},
                        "point": {"_target_": "test_benchmark.PointExample"},
                    },
                )
            )
            root.mkdir()
            run(cfg, root)
            return lambda name: np.load(root / (name + ".npy"))

        with tempfile.TemporaryDirectory() as tmp:
            a = trial(Path(tmp) / "a", 2)
            b = trial(Path(tmp) / "b", 8)
            np.testing.assert_array_equal(a("enkf/analysis_1"), b("enkf/analysis_1"))
            np.testing.assert_array_equal(a("enkf/free_3"), b("enkf/free_3"))
            self.assertFalse(np.allclose(a("enkf/background_3"), b("enkf/background_3")))
            np.testing.assert_array_equal(a("no_da/free_3"), a("no_da/analysis_3"))
            np.testing.assert_allclose(a("enkf/background_2"), 0.9 * a("enkf/analysis_1"))
            self.assertEqual(a("point/analysis_1").shape, (1, 1))
            self.assertAlmostEqual(a("point/free_3").item(), 0.5 * 0.9**2)

    def test_rbc_asymmetric_station(self):
        x, z = np.mgrid[:64, :64] / 64
        psi = np.sin(2 * np.pi * x) + 2 * np.cos(2 * np.pi * z)
        states = np.stack([psi, x - z])[None]
        obs = Observation(
            0, np.zeros(3), np.ones(3), np.array([[0.375, 0.125]] * 3), ("T", "u", "w")
        )
        expected = [1.125, 4 * np.pi / np.sqrt(2), -2 * np.pi / np.sqrt(2)]
        np.testing.assert_allclose(RBC.observe(states, obs)[0], expected)


if __name__ == "__main__":
    unittest.main()
