"""Methods use native tensors [members, channels, *space]."""

import numpy as np


class NoDA:
    def initialize(self, spec, seed):
        pass

    def update(self, background, obs, observe):
        return background.copy()


class DapperUpdate:
    def __init__(self, variant):
        if variant not in ("Sqrt", "PertObs"):
            raise ValueError(variant)
        self.variant = variant

    def initialize(self, spec, seed):
        self.next_seed = seed

    def update(self, background, obs, observe):
        from dapper import set_seed
        from dapper.da_methods.ensemble import EnKF_analysis
        from dapper.tools.randvars import GaussRV

        n = len(background)
        if n < 2:
            raise ValueError("DAPPER requires >=2 members")
        pred = observe(background)
        np.testing.assert_equal(pred.shape, (n, len(obs.values)))
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite simulated observations")
        noise = GaussRV(C=np.square(obs.sigma), M=len(obs.values))
        set_seed(self.next_seed)
        self.next_seed += 1
        analysis = EnKF_analysis(
            background.reshape(n, -1), pred, noise, obs.values, self.variant
        )
        return analysis.reshape(background.shape)
