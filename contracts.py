"""Public inputs. A plugin never receives the case loader, truth or future batches."""

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class Spec:
    state: tuple[str, ...]
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    channels: tuple[str, ...]
    time_unit: str


@dataclass(frozen=True)
class Observation:
    time: float
    values: np.ndarray
    sigma: np.ndarray  # diagonal standard deviations, not variances
    positions: np.ndarray  # one row per scalar
    channels: tuple[str, ...]


class Algorithm(Protocol):
    def initialize(self, spec: Spec, seed: int) -> None: ...
    def update(
        self,
        background: np.ndarray,
        obs: Observation,
        observe: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray: ...


class Case(Protocol):
    spec: Spec

    def load(self, frames, seed): ...
    def observe(self, states, obs: Observation) -> np.ndarray: ...
    def validate(self, states): ...
    def forecast(self, states, times): ...
    def score(self, states, reference, obs: Observation): ...
