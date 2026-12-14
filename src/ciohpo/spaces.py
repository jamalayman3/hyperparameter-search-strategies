"""Search spaces and budgets.

Every method searches the unit cube [0, 1]^d through one shared decoder, so none gets a
differently shaped space.

Usage:  python -m ciohpo.spaces
"""
import math
from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd

from .config import load_config, path
from .models import MODELS


@dataclass(frozen=True)
class Param:
    name: str
    kind: str  # "int" | "float" | "cat"
    low: float = 0.0
    high: float = 1.0
    log: bool = False
    choices: tuple = ()

    def decode(self, u: float):
        u = min(max(float(u), 0.0), 1.0)
        if self.kind == "cat":
            return self.choices[min(int(u * len(self.choices)), len(self.choices) - 1)]
        if self.kind == "int":
            # Equal-width bins: every integer in [low, high] owns the same share of [0, 1].
            return int(min(math.floor(self.low + u * (self.high - self.low + 1)), self.high))
        if self.log:
            return float(math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low))))
        return float(self.low + u * (self.high - self.low))

    def describe(self) -> dict:
        if self.kind == "cat":
            return {"type": "categorical", "range": " / ".join(map(str, self.choices)), "scale": "-"}
        rng = f"{self.low:g} - {self.high:g}"
        return {"type": "integer" if self.kind == "int" else "continuous", "range": rng,
                "scale": "log" if self.log else "linear"}


@dataclass(frozen=True)
class SearchSpace:
    model: str
    params: tuple[Param, ...]

    @property
    def dim(self) -> int:
        return len(self.params)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    def decode(self, u) -> dict:
        u = np.asarray(u, dtype=float)
        if u.shape != (self.dim,):
            raise ValueError(f"{self.model}: expected a point of shape ({self.dim},), got {u.shape}")
        return {p.name: p.decode(x) for p, x in zip(self.params, u)}

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Uniform random points in the unit cube (random search, initial populations)."""
        return rng.random((n, self.dim))

    def grid(self, levels: dict[str, int]) -> np.ndarray:
        """Full factorial grid at cell centres (i + 0.5) / k, so each point stands for an equal-sized cell."""
        axes = [(np.arange(levels[p.name]) + 0.5) / levels[p.name] for p in self.params]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)


@dataclass(frozen=True)
class Budget:
    model: str
    evaluations: int
    population: int
    generations: int
    grid_levels: dict


@cache
def get_space(model: str) -> SearchSpace:
    spec = load_config()["search_spaces"][model]
    params = []
    for name, s in spec.items():
        if s["type"] == "cat":
            params.append(Param(name, "cat", choices=tuple(s["choices"])))
        elif s["type"] in ("int", "float"):
            if s["type"] == "int" and s.get("log"):
                raise ValueError(f"{model}.{name}: log scale is only supported for floats")
            params.append(Param(name, s["type"], float(s["low"]), float(s["high"]), bool(s.get("log", False))))
        else:
            raise ValueError(f"{model}.{name}: unknown type {s['type']!r}")
    return SearchSpace(model, tuple(params))


@cache
def get_budget(model: str) -> Budget:
    """Budget from config, checked for the fairness rule: grid size = population x generations = budget."""
    b = load_config()["budgets"][model]
    space = get_space(model)
    levels = dict(b["grid"])
    if list(levels) != space.names:
        raise ValueError(f"{model}: grid levels {list(levels)} must list the space's parameters {space.names} in order")
    for p in space.params:
        if p.kind == "cat" and levels[p.name] != len(p.choices):
            raise ValueError(f"{model}.{p.name}: a categorical grid axis must have one level per choice")
    grid_size = math.prod(levels.values())
    if not (b["evaluations"] == b["population"] * b["generations"] == grid_size):
        raise ValueError(f"{model}: budget {b['evaluations']}, population x generations "
                         f"{b['population'] * b['generations']} and grid size {grid_size} must all match")
    return Budget(model, b["evaluations"], b["population"], b["generations"], levels)


def summary_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    params, budgets = [], []
    for model in MODELS:
        space, b = get_space(model), get_budget(model)
        for p in space.params:
            k = b.grid_levels[p.name]
            centres = [p.decode((i + 0.5) / k) for i in range(k)]
            shown = ", ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in centres)
            params.append({"model": model, "hyperparameter": p.name, **p.describe(),
                           "grid_levels": k, "grid_values": shown})
        budgets.append({"model": model, "dimensions": space.dim,
                        "types": ", ".join(sorted({p.describe()["type"] for p in space.params})),
                        "budget": b.evaluations, "population": b.population,
                        "generations": b.generations, "grid": " x ".join(map(str, b.grid_levels.values()))})
    return pd.DataFrame(params), pd.DataFrame(budgets)


def main() -> None:
    params, budgets = summary_tables()
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(params.to_string(index=False), "\n")
        print(budgets.to_string(index=False))
    out = path("results/phase2")
    out.mkdir(parents=True, exist_ok=True)
    params.to_csv(out / "search_spaces.csv", index=False)
    budgets.to_csv(out / "budgets.csv", index=False)
    print(f"\nWrote {out / 'search_spaces.csv'} and budgets.csv")


if __name__ == "__main__":
    main()
