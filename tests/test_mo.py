"""A+ extension: NSGA-II arms spend exactly the budget; geometry helpers match reference implementations."""
import math
import zlib

import numpy as np
import pandas as pd
import pytest
from pymoo.indicators.hv import HV
from pymoo.operators.survival.rank_and_crowding.metrics import get_crowding_function
from test_searchers import fake_evaluate

from ciohpo.mo_analysis import hypervolume_2d, knee_points, pareto_mask
from ciohpo.objective import BudgetedObjective
from ciohpo.searchers import MO_METHODS, LogSizeCrowding, method_seed, run_search
from ciohpo.spaces import get_budget


def fake_bi_evaluate(model, params, seed):
    """Conflicting objectives: bigger settings fit better but cost size (like real models)."""
    r = fake_evaluate(model, params, seed)
    first = next(iter(params.values()))
    r["model_size"] = float(10 ** (1 + 3 * (zlib.crc32(repr(first).encode()) % 1000) / 1000))
    r["rmse"] = r["rmse"] + 1.0 / math.log10(r["model_size"])
    return r


@pytest.mark.parametrize("method", MO_METHODS)
@pytest.mark.parametrize("model", ["rf", "xgb", "svm"])
def test_nsga2_arms_spend_exactly_the_budget(model, method):
    obj = BudgetedObjective(model, method, 0, evaluate_fn=fake_bi_evaluate)
    run_search(method, obj, 0)
    assert obj.used == get_budget(model).evaluations


def test_baseline_method_seeds_unchanged_by_the_extension():
    for i, m in enumerate(("grid", "random", "ga", "de", "pso")):
        assert method_seed(3, m) == int(np.random.SeedSequence([3, i]).generate_state(1)[0])


def test_log_size_crowding_is_standard_crowding_on_log_size():
    rng = np.random.default_rng(1)
    F = np.column_stack([rng.random(12), 10 ** (1 + 4 * rng.random(12))])
    G = F.copy()
    G[:, 1] = np.log10(G[:, 1])
    assert np.allclose(LogSizeCrowding().do(F), get_crowding_function("cd").do(G))


def test_pareto_mask_and_hypervolume_match_pymoo():
    rng = np.random.default_rng(2)
    F = rng.random((60, 2))
    mask = pareto_mask(F)
    for i in range(len(F)):  # brute-force dominance check
        dominated = np.any(np.all(F[i] >= F, axis=1) & np.any(F[i] > F, axis=1))
        assert mask[i] == (not dominated)
    ref = np.array([1.1, 1.1])
    assert hypervolume_2d(F, ref) == pytest.approx(HV(ref_point=ref)(F))


def test_knee_is_the_smallest_archive_model_within_tolerance_of_each_baseline_best():
    u ={"u_C": 0.5, "u_gamma": 0.5, "u_kernel": 0.2}
    base = pd.DataFrame([{"model": "svm", "seed": 0, "method": "ga", "rmse": 5.0, "model_size": 500.0, **u},
                         {"model": "svm", "seed": 0, "method": "ga", "rmse": 6.0, "model_size": 50.0, **u}])
    mo = pd.DataFrame([{"model": "svm", "seed": 0, "method": "nsga2", "rmse": r, "model_size": s, **u}
                       for r, s in [(4.9, 800.0), (5.05, 300.0), (5.2, 100.0)]])
    k = knee_points(mo, base, tol=0.1).set_index("arm")
    assert k.loc["nsga2", "found"] and k.loc["nsga2", "knee_size"] == 300.0
    assert k.loc["nsga2", "size_ratio"] == pytest.approx(500 / 300)
    assert not k.loc["nsga2_log", "found"]  # no archive for that arm in this toy example


def test_hypervolume_simple_cases():
    assert hypervolume_2d(np.array([[0.0, 0.0]]), (1, 1)) == pytest.approx(1.0)
    assert hypervolume_2d(np.array([[0.0, 0.5], [0.5, 0.0]]), (1, 1)) == pytest.approx(0.75)
    assert hypervolume_2d(np.array([[2.0, 2.0]]), (1, 1)) == 0.0
