"""Every search method spends exactly its budget, is reproducible, and the metaheuristics actually search."""
import math

import numpy as np
import pytest

from ciohpo.models import MODELS
from ciohpo.objective import BudgetedObjective
from ciohpo.searchers import METHODS, method_seed, run_search
from ciohpo.spaces import get_budget, get_space


def fake_evaluate(model, params, seed):
    """Smooth stand-in landscape (no model training) with a known optimum."""
    if model == "svm":
        score = (math.log10(params["C"]) - 1) ** 2 + (math.log10(params["gamma"]) + 2) ** 2 \
            + (0.5 if params["kernel"] == "poly" else 0.0)
    else:
        space = get_space(model)
        score = sum(((params[p.name] - p.low) / (p.high - p.low) - 0.3) ** 2 for p in space.params)
    return {"rmse": float(score), "rmse_fold_sd": 0.0, "mae": 0.0, "r2": 0.0,
            "model_size": 1.0, "wall_time_s": 0.0, "capped_folds": 0}


def run(model, method, seed=0):
    obj = BudgetedObjective(model, method, seed, evaluate_fn=fake_evaluate)
    run_search(method, obj, seed)
    return obj


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("method", METHODS)
def test_every_method_uses_exactly_the_budget(model, method):
    assert run(model, method).used == get_budget(model).evaluations


@pytest.mark.parametrize("method", METHODS)
def test_same_seed_reproduces_the_search_exactly(method):
    a, b = run("svm", method, seed=4).to_frame(), run("svm", method, seed=4).to_frame()
    assert np.array_equal(a.filter(like="u_").to_numpy(), b.filter(like="u_").to_numpy())


@pytest.mark.parametrize("method", ["random", "ga", "de", "pso"])
def test_different_seeds_search_differently(method):
    a, b = run("svm", method, seed=1).to_frame(), run("svm", method, seed=2).to_frame()
    assert not np.array_equal(a.filter(like="u_").to_numpy(), b.filter(like="u_").to_numpy())


def test_grid_visits_every_grid_point_exactly_once():
    df = run("rf", "grid").to_frame()
    assert len(df.drop_duplicates(subset=[c for c in df if c.startswith("u_")])) == get_budget("rf").evaluations


@pytest.mark.parametrize("method", ["ga", "de", "pso"])
def test_metaheuristics_improve_on_their_initial_population(method):
    pop = get_budget("svm").population
    df = run("svm", method, seed=0).to_frame()
    assert df["rmse"].min() < df["rmse"].iloc[:pop].min()


def test_methods_get_independent_random_streams():
    seeds = {method_seed(0, m) for m in METHODS}
    assert len(seeds) == len(METHODS)
    assert method_seed(0, "ga") != method_seed(1, "ga")
