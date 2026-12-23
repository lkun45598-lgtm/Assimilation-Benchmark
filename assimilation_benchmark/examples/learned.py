"""A diagnostic learned correction on grid-aligned scalar measurements."""

import json
from pathlib import Path

import numpy as np


def features(x):
    return np.tanh(x[..., None] * np.array([0.125, 0.5, 1.0]))


def train():
    # Synthetic background errors in sensor standard deviations. No case data.
    rng = np.random.default_rng(42)
    error = rng.laplace(size=8192)
    innovation = error + rng.normal(size=len(error))
    hidden = features(innovation)
    weights = np.linalg.lstsq(hidden, error, rcond=None)[0]
    residual = error - hidden @ weights
    return dict(weights=weights.tolist(), scale=float(residual.std()))


class StationUpdate:
    """Use a fitted scalar network independently at each observed cell."""

    def __init__(self, point, samples=None, propagation=None, weights="weights.json"):
        self.point, self.samples = point, samples
        self.propagation = propagation or ("mean" if point else "members")
        self.path = Path(__file__).parent / weights

    def initialize(self, spec, seed):
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        model = json.loads(self.path.read_text())
        self.weights, self.scale = model["weights"], model["scale"]
        self.provenance = dict(
            weights=self.path.name,
            training="synthetic Laplace errors, seed 42",
            preprocessing="innovation / sigma",
            device="cpu",
        )

    def state_dict(self):
        return self.rng.bit_generator.state

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state

    def update(self, background, obs, observe):
        x = background
        if self.samples:
            x = x[self.rng.integers(len(x), size=self.samples)]
        innovation = (obs.values - observe(x)) / obs.sigma
        correction = features(innovation) @ self.weights
        if self.samples:
            correction += self.rng.normal(0, self.scale, correction.shape)
        grid = self.spec.local_grid
        delta = np.zeros_like(grid.fields(x))
        counts = np.zeros(delta.shape[1:], int)
        for j, (name, position) in enumerate(zip(obs.channels, obs.positions)):
            cell = tuple(
                axis.index(p)
                for axis, p in zip(self.spec.coordinates, position, strict=True)
            )
            index = (self.spec.channels.index(name), *cell)
            delta[(slice(None), *index)] += correction[:, j] * obs.sigma[j]
            counts[index] += 1
        # Average repeated readings after conversion to physical units.
        delta /= np.maximum(counts, 1)
        return x + grid.to_native_increment(delta)


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
