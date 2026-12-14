"""The budget enforcer: hard stop at the budget, complete logging, best-so-far tracking."""
import numpy as np
import pytest

from ciohpo.objective import BudgetedObjective, BudgetExhausted


def fake_evaluate(model, params, seed):
    """Cheap deterministic stand-in, so budget logic is tested without training models."""
    score = sum(v for v in params.values() if isinstance(v, (int, float)))
    return {"rmse": float(score), "rmse_fold_sd": 0.0, "mae": 0.0, "r2": 0.0,
            "model_size": 1.0, "wall_time_s": 0.0, "capped_folds": 0}


def make(budget=5, model="svm"):
    return BudgetedObjective(model, "test", seed=0, budget=budget, evaluate_fn=fake_evaluate)


def test_default_budget_comes_from_config():
    assert BudgetedObjective("rf", "test", 0, evaluate_fn=fake_evaluate).budget == 144


def test_hard_stop_exactly_at_budget():
    obj, rng = make(budget=5), np.random.default_rng(0)
    for u in rng.random((5, 3)):
        obj(u)
    with pytest.raises(BudgetExhausted):
        obj(rng.random(3))
    assert obj.used == 5 and obj.remaining == 0
    assert list(obj.to_frame()["eval"]) == [0, 1, 2, 3, 4]


def test_repeated_setting_still_counts():
    obj, u = make(), np.full(3, 0.5)
    obj(u), obj(u)
    assert obj.used == 2


def test_best_so_far_never_gets_worse():
    obj = make(budget=30)
    for u in np.random.default_rng(1).random((30, 3)):
        obj(u)
    df = obj.to_frame()
    assert np.all(np.diff(df["best_rmse"]) <= 0)
    assert df["best_rmse"].iloc[-1] == df["rmse"].min() == obj.best["rmse"]


def test_out_of_bounds_points_are_clipped_and_logged_clipped():
    obj = make()
    obj(np.array([-0.5, 2.0, 0.5]))
    row = obj.to_frame().iloc[0]
    assert row["u_C"] == 0.0 and row["u_gamma"] == 1.0
    assert row["hp_C"] == pytest.approx(0.01) and row["hp_gamma"] == pytest.approx(1.0)


def test_real_evaluation_logs_hyperparameters_and_metrics():
    obj = BudgetedObjective("svm", "test", seed=0, budget=1)
    obj(np.full(3, 0.5))
    cols = set(obj.to_frame().columns)
    assert {"hp_C", "hp_gamma", "hp_kernel", "u_C", "rmse", "model_size", "wall_time_s",
            "capped_folds", "best_rmse", "method", "seed", "eval"} <= cols
