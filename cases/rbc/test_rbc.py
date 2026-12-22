"""RBC configuration and station conventions, independent of the solver environment."""

import unittest
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from cases.rbc import RBC
from contracts import Observation


class TestRBC(unittest.TestCase):
    def test_case_config(self):
        config_dir = Path(__file__).resolve().parents[2] / "conf"
        with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
            cfg = compose(config_name="config", overrides=["case=rbc"])
        case = instantiate(cfg.case)
        self.assertIsInstance(case, RBC)
        self.assertEqual(case.sites.shape, (16, 2))

    def test_asymmetric_station(self):
        x, z = np.mgrid[:64, :64] / 64
        psi = np.sin(2 * np.pi * x) + 2 * np.cos(2 * np.pi * z)
        states = np.stack([psi, x - z])[None]
        obs = Observation(
            0, np.zeros(3), np.ones(3), np.array([[0.375, 0.125]] * 3), ("T", "u", "w")
        )
        expected = [1.125, 4 * np.pi / np.sqrt(2), -2 * np.pi / np.sqrt(2)]
        np.testing.assert_allclose(RBC.observe(states, obs)[0], expected)
