"""P1. Native solver arrays are [member, channel, x, z]."""

import os
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np

from contracts import LocalGrid, Observation, Spec


def physical(states):
    psi, theta = states[:, 0], states[:, 1]
    k = 2 * np.pi * np.fft.fftfreq(64, d=1 / 64)
    hat = np.fft.fft2(psi)
    u = np.fft.ifft2(-1j * k[None, :] * hat).real
    w = np.fft.ifft2(1j * k[:, None] * hat).real
    return np.stack([theta + 1 - np.arange(64) / 64, u, w], axis=1)


def grid_distances(positions):
    """Minimum periodic distance from each grid point to each reading, in cells."""
    points = np.indices((64, 64)).reshape(2, -1).T
    delta = abs(points[:, None] - positions * 64)
    return np.linalg.norm(np.minimum(delta, 64 - delta), axis=-1)


def native_increment(delta):
    """Project velocity increments onto incompressible modes and recover Δψ."""
    k = 2 * np.pi * np.fft.fftfreq(64, d=1 / 64)
    k2 = k[:, None] ** 2 + k**2
    k2[0, 0] = 1  # The mean is removed below.
    theta, u, w = np.fft.fft2(delta).transpose(1, 0, 2, 3)
    psi = 1j * (k * u - k[:, None] * w) / k2
    modes = np.stack([psi, theta], axis=1)
    modes[:, :, 0, 0] = 0
    modes[:, :, 32, :] = 0
    modes[:, :, :, 32] = 0
    return np.fft.ifft2(modes).real


class RBC:
    source_keys = ("truth", "projected", "native")
    runtime_keys = ("solver_python", "workers", "timeout")
    spec = Spec(
        ("psi", "theta"),
        ("x", "z"),
        (2, 64, 64),
        ("T", "u", "w"),
        "Tff",
        LocalGrid(physical, native_increment, grid_distances),
        targets=("T", "u", "w"),
        coordinates=(tuple(i / 64 for i in range(64)),) * 2,
        coordinate_system="Cartesian unit square",
        boundaries=("periodic", "periodic"),
        units=tuple(
            (key, "nondimensional") for key in ("x", "z", "psi", "theta", "T", "u", "w")
        ),
        parameters=(("Ra", 6.2e7), ("Pr", 1.0)),
    )

    def __init__(
        self,
        truth,
        projected,
        native,
        solver_python,
        workers,
        timeout,
        safety,
        background_times,
        station_axis,
        sigma,
        channels=("T", "u", "w"),
    ):
        self.truth, self.projected, self.native = truth, projected, native
        self.solver_python, self.workers = solver_python, workers
        self.timeout, self.safety = timeout, safety
        self.background_times = np.array(background_times, float)
        self.sites = np.array([(x, z) for z in station_axis for x in station_axis])
        self.sigma = np.array(sigma, float)
        self.channels = tuple(channels)
        if len(set(channels)) != len(channels) or not set(channels) <= set(
            self.spec.channels
        ):
            raise ValueError("Choose distinct channels from T, u, w")
        if (
            self.sites.size == 0
            or np.any((self.sites < 0) | (self.sites >= 1))
            or not np.allclose(self.sites * 64, np.rint(self.sites * 64))
            or len(np.unique(self.sites, axis=0)) != len(self.sites)
            or self.sigma.shape != (3,)
            or not np.all(self.sigma > 0)
        ):
            raise ValueError("Expected unique native grid sites and three positive sigmas")

    def station_batch(self, time, clean, rng):
        # Draw in canonical order so ablations retain exactly the same sensor noise.
        noisy = clean + rng.normal(size=clean.shape) * self.sigma
        indices = [self.spec.channels.index(c) for c in self.channels]
        return Observation(
            float(time),
            noisy[:, indices].ravel(),
            np.tile(self.sigma[indices], len(clean)),
            np.repeat(self.sites, len(indices), axis=0),
            self.channels * len(clean),
        )

    def load(self, frames, seed):
        with h5py.File(self.native) as f:
            clock = f["time_Tff"][:]
            idx = np.array([np.argmin(abs(clock - t)) for t in self.background_times])
            if not f.attrs["completed"] or not np.all(np.diff(idx) > 0):
                raise ValueError("Background must use distinct increasing snapshots")
            np.testing.assert_allclose(clock[idx], self.background_times, atol=1e-9, rtol=0)
            initial = f["state"][idx]
        x, z = np.rint(self.sites.T * 256).astype(int)
        batches, reference = [], []
        rng = np.random.default_rng(seed)
        with h5py.File(self.truth) as fine, h5py.File(self.projected) as coarse:
            times = fine["time_Tff"][:]
            np.testing.assert_array_equal(times, coarse["time_Tff"][:])
            if (
                fine.attrs["layout"] != "time,x,z"
                or not coarse.attrs["completed"]
                or fine.attrs["temperature"] != "T=1-z+theta"
                or fine.attrs["Ra"] != 6.2e7
                or fine.attrs["Pr"] != 1
            ):
                raise ValueError("Unexpected RBC metadata")
            np.testing.assert_allclose(fine["x"][:][x], self.sites[:, 0])
            np.testing.assert_allclose(fine["z"][:][z], self.sites[:, 1])
            for frame in frames[1:]:
                ref = coarse["fields"][frame, :3].copy()
                ref[0] += 1 - np.arange(64) / 64
                np.testing.assert_allclose(
                    physical(coarse["state"][frame : frame + 1])[0], ref, atol=1e-9
                )
                reference.append(ref)
                clean = np.stack(
                    [fine[key][frame][x, z] for key in ("theta", "u", "w")], axis=1
                ).astype(float)
                clean[:, 0] += 1 - self.sites[:, 1]
                batches.append(self.station_batch(times[frame], clean, rng))
        return initial, times, batches, reference

    @staticmethod
    def observe(states, obs):
        i, j = np.rint(obs.positions.T * 64).astype(int)
        c = np.array([RBC.spec.channels.index(k) for k in obs.channels], dtype=int)
        return physical(states)[:, c, i, j]

    @staticmethod
    def validate(states):
        if states.ndim != 4 or states.shape[1:] != RBC.spec.shape:
            raise ValueError("Invalid RBC state shape")
        if np.max(np.abs(states.mean(axis=(-2, -1)))) > 1e-9:
            raise ValueError("RBC mean constraint failed")
        spectra = np.fft.fft2(states, norm="forward")
        if max(abs(spectra[:, :, 32, :]).max(), abs(spectra[:, :, :, 32]).max()) > 1e-9:
            raise ValueError("Unsupported Nyquist modes in RBC state")
        if np.hypot(*physical(states)[:, 1:].transpose(1, 0, 2, 3)).max() >= 10:
            raise ValueError("Velocity safety threshold exceeded")

    def forecast(self, states, times):
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMPI_MCA_pml="ob1",
            OMPI_MCA_btl="self,sm,tcp",
            MPLBACKEND="Agg",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(
                path / "input.npz",
                states=states,
                targets=times[1:] - times[0],
                workers=self.workers,
                safety=self.safety,
            )
            subprocess.run(
                [self.solver_python, str(Path(__file__).with_name("solver.py")), str(path)],
                env=env,
                check=True,
                timeout=self.timeout,
            )
            with np.load(path / "output.npz", allow_pickle=False) as result:
                updated = result["states"]
        return updated

    @staticmethod
    def score(states, reference, obs):
        from dapper.stats import crps_ens

        fields = physical(states)
        error = fields.mean(0) - reference
        if len(fields) > 1:
            spread = fields.std(0, ddof=1)
            crps = crps_ens(reference, fields)
        x, z = np.rint(obs.positions.T * 64).astype(int)
        sites = np.zeros(RBC.spec.shape[1:], bool)
        sites[x, z] = True
        for k, name in enumerate(RBC.spec.channels):
            selected = np.asarray(obs.channels, dtype=str) == name
            direct = np.zeros_like(sites)
            direct[x[selected], z[selected]] = True
            for region, mask in (
                ("all", np.ones_like(sites)),
                ("stations", sites),
                ("off_station", ~sites),
                ("direct", direct),
                ("not_direct", ~direct),
            ):
                count = int(mask.sum())

                def rms(v):
                    return float(np.sqrt(np.mean(v[k, mask] ** 2))) if count else None

                yield dict(
                    region=region,
                    count=count,
                    channel=name,
                    rmse=rms(error),
                    spread=rms(spread) if len(fields) > 1 else None,
                    crps=float(crps[k, mask].mean()) if count and len(fields) > 1 else None,
                )
