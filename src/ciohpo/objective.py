"""BudgetedObjective: the only way a search method can evaluate a setting.

It logs every evaluation and stops at exactly the budget.
"""
import math
import time

import numpy as np
import pandas as pd

from .evaluator import evaluate
from .spaces import get_budget, get_space


class BudgetExhausted(RuntimeError):
    """Raised when a search method asks for more evaluations than its budget allows."""


class BudgetedObjective:
    def __init__(self, model: str, method: str, seed: int, budget: int | None = None, evaluate_fn=evaluate):
        self.model, self.method, self.seed = model, method, seed
        self.space = get_space(model)
        self.budget = get_budget(model).evaluations if budget is None else int(budget)
        self._evaluate = evaluate_fn
        self.records: list[dict] = []
        self.best: dict | None = None
        # elapsed_s includes the search method's own overhead, not just model fitting.
        self._t0 = time.perf_counter()

    @property
    def used(self) -> int:
        return len(self.records)

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def __call__(self, u) -> float:
        """Evaluate one encoded point; returns its CV RMSE (lower is better)."""
        if self.used >= self.budget:
            raise BudgetExhausted(f"{self.model}/{self.method}/seed {self.seed}: "
                                  f"all {self.budget} evaluations already used")
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)  # repair out-of-bounds moves (e.g. PSO)
        params = self.space.decode(u)
        result = self._evaluate(self.model, params, self.seed)
        prev_best = self.records[-1]["best_rmse"] if self.records else math.inf
        record = {
            "model": self.model, "method": self.method, "seed": self.seed, "eval": self.used,
            **{f"u_{n}": float(x) for n, x in zip(self.space.names, u)},
            **{f"hp_{k}": v for k, v in params.items()},
            **result,
            "best_rmse": min(prev_best, result["rmse"]),
            "elapsed_s": time.perf_counter() - self._t0,  # wall-clock since search start
        }
        self.records.append(record)
        if self.best is None or result["rmse"] < self.best["rmse"]:
            self.best = record
        return result["rmse"]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def save(self, file) -> None:
        self.to_frame().to_csv(file, index=False)
