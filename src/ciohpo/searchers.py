"""The search methods. Each one spends exactly the objective's budget.

grid       full-factorial grid at the budgeted resolution, visited in a seeded random order
random     B uniform random points
ga         real-coded GA: binary tournament, SBX (p 0.9, eta 15), polynomial mutation (1/d, eta 20), elitism
de         DE/rand/1/bin, F = 0.5, CR = 0.9
pso        global-best PSO, w = 0.7298, c1 = c2 = 1.49618, velocity clamp 20%
nsga2      NSGA-II on (CV RMSE, model size), same operators and budget as the GA (A+ extension)
nsga2_log  NSGA-II with crowding distance measured on log10 model size (section 7.6 modification)

All metaheuristics start from uniform random points; operator settings are textbook values.
"""
import contextlib

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.algorithms.soo.nonconvex.ga import GA, comp_by_cv_and_fitness
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.config import Config
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
from pymoo.operators.survival.rank_and_crowding.metrics import CrowdingDiversity, get_crowding_function
from pymoo.optimize import minimize

from .objective import BudgetedObjective, BudgetExhausted
from .spaces import get_budget

Config.warnings["not_compiled"] = False

METHODS = ("grid", "random", "ga", "de", "pso")
MO_METHODS = ("nsga2", "nsga2_log")
# Appended last, so the baseline method ids (0-4) never change.
_METHOD_IDS = {m: i for i, m in enumerate(METHODS + MO_METHODS)}


def method_seed(seed: int, method: str) -> int:
    """Independent random stream per (seed, method), so no two methods share random numbers."""
    return int(np.random.SeedSequence([seed, _METHOD_IDS[method]]).generate_state(1)[0])


def grid_search(obj: BudgetedObjective, seed: int) -> None:
    points = obj.space.grid(get_budget(obj.model).grid_levels)
    order = np.random.default_rng(method_seed(seed, "grid")).permutation(len(points))
    for u in points[order]:
        obj(u)


def random_search(obj: BudgetedObjective, seed: int) -> None:
    rng = np.random.default_rng(method_seed(seed, "random"))
    for u in obj.space.sample(rng, obj.budget):
        obj(u)


class _Problem(ElementwiseProblem):
    """Adapter: pymoo minimises F(x) over x in [0, 1]^d; F is our budgeted CV RMSE."""

    def __init__(self, obj: BudgetedObjective):
        super().__init__(n_var=obj.space.dim, n_obj=1, xl=0.0, xu=1.0)
        self.obj = obj

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = self.obj(x)


def _run_pymoo(obj: BudgetedObjective, algorithm, seed: int, method: str) -> None:
    # Safety net: population x generations == budget, so pymoo stops at exactly B.
    with contextlib.suppress(BudgetExhausted):
        minimize(_Problem(obj), algorithm, termination=("n_eval", obj.budget),
                 seed=method_seed(seed, method), verbose=False)


def genetic_algorithm(obj: BudgetedObjective, seed: int) -> None:
    pop = get_budget(obj.model).population
    algorithm = GA(
        pop_size=pop,
        n_offsprings=pop,
        sampling=FloatRandomSampling(),
        selection=TournamentSelection(func_comp=comp_by_cv_and_fitness, pressure=2),
        crossover=SBX(prob=0.9, prob_var=0.5, eta=15),
        mutation=PM(prob=1.0, eta=20),  # per-variable probability defaults to 1/d
        eliminate_duplicates=True,
    )
    _run_pymoo(obj, algorithm, seed, "ga")


def differential_evolution(obj: BudgetedObjective, seed: int) -> None:
    algorithm = DE(
        pop_size=get_budget(obj.model).population,
        sampling=FloatRandomSampling(),
        variant="DE/rand/1/bin",
        F=0.5,
        CR=0.9,
        jitter=False,
        prob_mut=0.0,  # disable pymoo's extra polynomial mutation -> textbook DE
    )
    _run_pymoo(obj, algorithm, seed, "de")


def particle_swarm(obj: BudgetedObjective, seed: int) -> None:
    algorithm = PSO(
        pop_size=get_budget(obj.model).population,
        sampling=FloatRandomSampling(),
        w=0.7298,
        c1=1.49618,
        c2=1.49618,
        adaptive=False,
        initial_velocity="random",
        max_velocity_rate=0.2,
        pertube_best=False,
    )
    _run_pymoo(obj, algorithm, seed, "pso")


class _BiProblem(ElementwiseProblem):
    """pymoo adapter for the A+ extension: minimise (CV RMSE, model size)."""

    def __init__(self, obj: BudgetedObjective):
        super().__init__(n_var=obj.space.dim, n_obj=2, xl=0.0, xu=1.0)
        self.obj = obj

    def _evaluate(self, x, out, *args, **kwargs):
        rmse = self.obj(x)
        out["F"] = [rmse, self.obj.records[-1]["model_size"]]


class LogSizeCrowding(CrowdingDiversity):
    """NSGA-II crowding distance with model size on a log10 scale."""

    _cd = get_crowding_function("cd")

    def _do(self, F, n_remove=None):
        G = np.array(F, dtype=float, copy=True)
        G[:, 1] = np.log10(np.maximum(G[:, 1], 1.0))
        return self._cd.do(G, n_remove=n_remove)


def _nsga2(obj: BudgetedObjective, seed: int, method: str, crowding) -> None:
    pop = get_budget(obj.model).population
    algorithm = NSGA2(
        pop_size=pop,
        n_offsprings=pop,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, prob_var=0.5, eta=15),
        mutation=PM(prob=1.0, eta=20),
        survival=RankAndCrowding(crowding_func=crowding),
        eliminate_duplicates=True,
    )
    with contextlib.suppress(BudgetExhausted):
        minimize(_BiProblem(obj), algorithm, termination=("n_eval", obj.budget),
                 seed=method_seed(seed, method), verbose=False)


def nsga2(obj: BudgetedObjective, seed: int) -> None:
    _nsga2(obj, seed, "nsga2", "cd")


def nsga2_log(obj: BudgetedObjective, seed: int) -> None:
    _nsga2(obj, seed, "nsga2_log", LogSizeCrowding())


SEARCHERS = {
    "grid": grid_search,
    "random": random_search,
    "ga": genetic_algorithm,
    "de": differential_evolution,
    "pso": particle_swarm,
    "nsga2": nsga2,
    "nsga2_log": nsga2_log,
}


def run_search(method: str, obj: BudgetedObjective, seed: int) -> None:
    """Run one search to completion and verify it used exactly its budget."""
    if method not in SEARCHERS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS + MO_METHODS}")
    if obj.budget != get_budget(obj.model).evaluations:
        raise ValueError(f"{obj.model}: objective budget {obj.budget} differs from the configured budget")
    SEARCHERS[method](obj, seed)
    if obj.used != obj.budget:
        raise RuntimeError(f"{obj.model}/{method}/seed {seed}: used {obj.used} of {obj.budget} evaluations")
