"""Public inputs. A plugin never receives the case loader, truth or future batches."""

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class LocalGrid:
    """Co-located fields [member, channel, *space] and their native increments."""

    fields: Callable[[np.ndarray], np.ndarray]
    to_native_increment: Callable[[np.ndarray], np.ndarray]
    distances: Callable[[np.ndarray], np.ndarray]  # [flat grid point, observation]


@dataclass(frozen=True)
class Spec:
    state: tuple[str, ...]
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    channels: tuple[str, ...]
    time_unit: str
    local_grid: LocalGrid | None = None
    targets: tuple[str, ...] = ()
    coordinates: tuple[tuple[float, ...], ...] = ()
    coordinate_system: str = ""
    boundaries: tuple[str, ...] = ()
    units: tuple[tuple[str, str], ...] = ()
    parameters: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Observation:
    time: float
    values: np.ndarray
    sigma: np.ndarray  # diagonal standard deviations, not variances
    positions: np.ndarray  # one row per scalar
    channels: tuple[str, ...]
    dt: float | None = None  # since the previous scheduled opportunity


class Algorithm(Protocol):
    def initialize(self, spec: Spec, seed: int) -> None: ...
    def update(
        self,
        background: np.ndarray,
        obs: Observation,
        observe: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray: ...


class Restartable(Protocol):
    """Optional for methods and cases with persistent state beyond native arrays."""

    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...


class Case(Protocol):
    spec: Spec

    def observe(self, states, obs: Observation) -> np.ndarray: ...
    def validate(self, states): ...
    def forecast(self, states: np.ndarray, times: np.ndarray) -> np.ndarray: ...
    def score(self, states, reference, obs: Observation): ...


class SourceCase(Case, Protocol):
    """Only cases generating their own inputs need this hook."""

    def load(self, frames, seed): ...
