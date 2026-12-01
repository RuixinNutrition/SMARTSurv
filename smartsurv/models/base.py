"""Model interface.

Two families share one registry:

* ``tabular`` — :meth:`SurvivalModel.fit` receives scaled train arrays;
  :meth:`SurvivalModel.risk` scores the test array.
* ``sequence`` — :meth:`SurvivalModel.fit`/:meth:`SurvivalModel.risk` consume the
  cached sequence tensors carried in the :class:`TaskContext`.

Third-party submissions register a new class with
:func:`smartsurv.models.registry.register` and call the runner; no protocol code
needs to change.
"""
import abc
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch


@dataclass
class TaskContext:
    cohort: dict
    t0: float
    tr: np.ndarray
    te: np.ndarray
    ytime: np.ndarray
    yevent: np.ndarray
    at: float
    rng: np.random.Generator
    setting: str
    mech: str = "-"
    rate: float = 0.0
    repeat: int = 0
    seq: Optional[Tuple[torch.Tensor, torch.Tensor]] = field(default=None, repr=False)


class SurvivalModel(abc.ABC):
    family: str = "tabular"
    name: str = ""
    role: str = "main"          # "main" ranking arm | "supp" supplementary arm

    # tabular interface
    def fit(self, Xtr, ytr_t, ytr_e, ctx: TaskContext) -> None:
        raise NotImplementedError

    def risk(self, Xte) -> np.ndarray:
        raise NotImplementedError

    # sequence interface (override for sequence models)
    def fit_sequence(self, ctx: TaskContext) -> None:
        raise NotImplementedError

    def risk_sequence(self, ctx: TaskContext) -> np.ndarray:
        raise NotImplementedError
