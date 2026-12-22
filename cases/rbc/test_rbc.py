"""RBC configuration and station conventions, independent of the solver environment."""

import unittest
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from cases.rbc import RBC
from contracts import Observation
from methods import DapperLETKF, DapperUpdate


class TestRBC(unittest.TestCase):
    def test_case_config(self):
        config_dir = Path(__file__).resolve().parents[2] / "conf"
        with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
            cfg = compose(config_name="config", overrides=["case=rbc"])
        case = instantiate(cfg.case)
        self.assertIsInstance(case, RBC)
        self.assertEqual(case.sites.shape, (16, 2))
        self.assertIsInstance(instantiate(cfg.method.letkf), DapperLETKF)

    def test_periodic_distances(self):
        distances = RBC.spec.local_grid.distances(np.array([[0, 1 / 64]]))
        self.assertEqual(distances.reshape(64, 64)[63, 1], 1)
        self.assertEqual(distances.reshape(64, 64)[0, 63], 2)

    def test_channel_selection_and_masks(self):
        config_dir = Path(__file__).resolve().parents[2] / "conf"
        with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
            cfg = compose(config_name="config")
        full, temp = instantiate(cfg.case), instantiate(cfg.case, channels=["T"])
        rng, other = np.random.default_rng(901), np.random.default_rng(901)
        for t in (1, 2, 3):
            clean = np.full((16, 3), t)
            all_obs = full.station_batch(t, clean, rng)
            obs = temp.station_batch(t, clean, other)
            np.testing.assert_array_equal(obs.values, all_obs.values[::3])
            np.testing.assert_array_equal(obs.positions, all_obs.positions[::3])
            np.testing.assert_array_equal(obs.sigma, all_obs.sigma[::3])
        states = np.zeros((2, *full.spec.shape))
        rows = {
            (r["region"], r["channel"]): r
            for r in temp.score(states, np.zeros((3, 64, 64)), obs)
        }
        self.assertEqual(rows["direct", "T"]["count"], 16)
        self.assertEqual(rows["not_direct", "T"]["count"], 4080)
        for name in ("u", "w"):
            self.assertEqual(rows["stations", name]["count"], 16)
            self.assertEqual(rows["not_direct", name]["count"], 4096)
            self.assertEqual(rows["direct", name]["count"], 0)
            self.assertIsNone(rows["direct", name]["rmse"])

    def test_unlimited_letkf_recovers_global_etkf(self):
        x, z = np.mgrid[:64, :64] * (2 * np.pi / 64)
        rng = np.random.default_rng(11)
        modes = np.stack([np.sin(x + z), np.cos(x - 2 * z), np.sin(z)])
        states = rng.normal(size=(6, 2, 3)) @ modes.reshape(3, -1)
        states[:, 0] *= 0.01
        states = states.reshape(6, 2, 64, 64)
        obs = Observation(
            0,
            np.array([0.3, -0.1, 0.2]),
            np.array([0.1, 0.2, 0.2]),
            np.array([[0.375, 0.125]] * 3),
            ("T", "u", "w"),
        )

        def apply(method):
            method.initialize(RBC.spec, 19)
            result = method.update(states, obs, lambda x: RBC.observe(x, obs))
            RBC.validate(result)
            return result

        original = states.copy()
        global_result = apply(DapperUpdate("Sqrt"))
        np.testing.assert_allclose(apply(DapperLETKF(np.inf)), global_result, atol=1e-11)
        local = apply(DapperLETKF(8))
        self.assertFalse(np.allclose(local, global_result))
        np.testing.assert_array_equal(states, original)

    def test_asymmetric_station(self):
        x, z = np.mgrid[:64, :64] / 64
        psi = np.sin(2 * np.pi * x) + 2 * np.cos(2 * np.pi * z)
        states = np.stack([psi, x - z])[None]
        obs = Observation(
            0, np.zeros(3), np.ones(3), np.array([[0.375, 0.125]] * 3), ("T", "u", "w")
        )
        expected = [1.125, 4 * np.pi / np.sqrt(2), -2 * np.pi / np.sqrt(2)]
        np.testing.assert_allclose(RBC.observe(states, obs)[0], expected)
