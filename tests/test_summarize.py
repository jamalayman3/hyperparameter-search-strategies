"""The run health checks and the budget-adequacy table behave sensibly on complete synthetic runs."""
import numpy as np
import pandas as pd
from test_searchers import fake_evaluate

from ciohpo.objective import BudgetedObjective
from ciohpo.searchers import METHODS, run_search
from ciohpo.summarize import budget_table, check


def synthetic_runs(model="svm", seeds=(0, 1)) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        for method in METHODS:
            obj = BudgetedObjective(model, method, seed, evaluate_fn=fake_evaluate)
            run_search(method, obj, seed)
            frames.append(obj.to_frame())
    df = pd.concat(frames, ignore_index=True)
    df["config_hash"] = "test"
    return df


def test_complete_runs_pass_the_checks_and_a_missing_row_is_caught():
    df = synthetic_runs()
    assert check(df) == []
    assert check(df.drop(index=5)) != []


def test_budget_table_is_consistent():
    t = budget_table(synthetic_runs())
    assert set(t["method"]) == set(METHODS)
    assert (t["best_at_100"] <= t["best_at_25"]).all()   # best-so-far never gets worse
    assert (t["gain_last_quarter"] >= 0).all()
    assert np.allclose(t.loc[t["method"] == "random", "to_match_random"].le(1.0), True)
