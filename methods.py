"""Methods use native tensors [members, channels, *space]."""

import numpy as np


class NoDA:
    def __init__(self, point=False):
        self.point = point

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

    def state_dict(self):
        return {"next_seed": self.next_seed}

    def load_state_dict(self, state):
        self.next_seed = state["next_seed"]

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


class DapperLETKF:
    """DAPPER's LETKF analysis with one batch per physical grid point."""

    def __init__(self, cutoff):
        if cutoff <= 0:
            raise ValueError("GC support distance must be positive")
        # DAPPER 1.9.0 Gaspari-Cohn support ends at 2 * 1.82 * loc_rad.
        self.loc_rad = cutoff / 3.64

    def initialize(self, spec, seed):
        if spec.local_grid is None:
            raise ValueError("LETKF requires a case with a local_grid")
        self.grid = spec.local_grid

    def update(self, background, obs, observe):
        from dapper.da_methods.ensemble import local_analyses
        from dapper.tools.localization import inds_and_coeffs
        from dapper.tools.randvars import GaussRV

        n = len(background)
        if n < 2:
            raise ValueError("LETKF requires >=2 members")
        fields = self.grid.fields(background)
        distances = self.grid.distances(obs.positions)
        batches = np.arange(fields[0].size).reshape(fields.shape[1], -1).T

        def taper(batch):
            # The first channel's flat index is the grid point index.
            return inds_and_coeffs(distances[batch[0]], self.loc_rad, tag="GC")

        noise = GaussRV(C=np.square(obs.sigma), M=len(obs.values))
        # local_analyses writes into its first argument.
        analysis, _ = local_analyses(
            fields.reshape(n, -1).copy(),
            observe(background),
            noise.C,
            obs.values,
            batches,
            taper,
        )
        return background + self.grid.to_native_increment(
            analysis.reshape(fields.shape) - fields
        )
