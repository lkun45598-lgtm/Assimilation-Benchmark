"""Native 64x64 Dedalus integrations, no access to evaluation inputs required."""

import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def integrate(job):
    from dedalus.tools.config import config

    # Use a repeatable FFT plan across fresh forecast and resume processes.
    config["transforms-fftw"]["planning_rigor"] = "estimate"

    import dedalus.public as d3
    from mpi4py import MPI

    logging.getLogger("subsystems").setLevel(logging.WARNING)
    initial, targets, safety = job
    n = 64
    coords = d3.CartesianCoordinates("x", "z")
    dist = d3.Distributor(coords, dtype=np.float64, comm=MPI.COMM_SELF)
    xb = d3.RealFourier(coords["x"], size=n, bounds=(0, 1), dealias=3 / 2)
    zb = d3.RealFourier(coords["z"], size=n, bounds=(0, 1), dealias=3 / 2)
    ex, ez = coords.unit_vector_fields(dist)
    psi = dist.Field(name="psi", bases=(xb, zb))
    theta = dist.Field(name="theta", bases=(xb, zb))
    tau_psi = dist.Field(name="tau_psi")
    tau_theta = dist.Field(name="tau_theta")

    def dx(a):
        return d3.Differentiate(a, coords["x"])

    def dz(a):
        return d3.Differentiate(a, coords["z"])

    velocity = -dz(psi) * ex + dx(psi) * ez
    # Homogeneous, doubly periodic RBC at Ra=6.2e7 and Pr=1.
    nu = kappa = (6.2e7) ** (-0.5)
    mu = (2 * np.pi) ** 2.5
    problem = d3.IVP([psi, theta, tau_psi, tau_theta], namespace=locals())
    problem.add_equation(
        "dt(lap(psi)) - nu*lap(lap(psi)) - mu*psi + tau_psi = dx(theta) - velocity@grad(lap(psi))"
    )
    problem.add_equation(
        "dt(theta) - kappa*lap(theta) - dx(psi) + tau_theta = -velocity@grad(theta)"
    )
    problem.add_equation("integ(psi) = 0")
    problem.add_equation("integ(theta) = 0")
    solver = problem.build_solver(d3.RK443)
    x, z = dist.local_grids(xb, zb)
    ix, iz = np.rint(x * n).astype(int) % n, np.rint(z * n).astype(int) % n
    psi["g"], theta["g"] = initial[0, ix, iz], initial[1, ix, iz]
    cfl = d3.CFL(
        solver,
        initial_dt=0.001,
        cadence=5,
        safety=safety,
        threshold=0.1,
        max_change=1.25,
        min_change=0.5,
        max_dt=0.02,
    )
    cfl.add_velocity(velocity)
    for t in targets:
        while t - solver.sim_time > 1e-12:
            dt = min(cfl.compute_timestep(), t - solver.sim_time)
            if not np.isfinite(dt) or dt <= 0:
                raise FloatingPointError("Invalid timestep")
            solver.step(dt)
        psi.change_scales(1)
        theta.change_scales(1)
    if abs(solver.sim_time - targets[-1]) > 1e-10:
        raise RuntimeError("Missed forecast target")
    result = np.stack([psi["g"].copy(), theta["g"].copy()])
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite forecast")
    return result


def main():
    directory = Path(sys.argv[1])
    with np.load(directory / "input.npz", allow_pickle=False) as data:
        states, targets = data["states"], data["targets"]
        workers, safety = int(data["workers"]), float(data["safety"])
    if not (targets.size and np.all(np.diff(np.r_[0, targets]) > 0)):
        raise ValueError("Invalid time grid")
    jobs = [(x, targets, safety) for x in states]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        results = list(pool.map(integrate, jobs, chunksize=1))
    np.savez(directory / "output.npz", states=np.stack(results))


if __name__ == "__main__":
    main()
