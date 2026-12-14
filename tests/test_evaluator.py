"""The fitness function: runs for every model, is reproducible per seed, reports model size."""
import numpy as np
import pytest

from ciohpo.evaluator import evaluate, evaluate_test
from ciohpo.models import MODELS

# Small settings so the test suite stays fast.
FAST = {
    "rf": {"n_estimators": 20, "max_depth": 8, "min_samples_split": 2, "max_features": 0.5},
    "xgb": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.3, "subsample": 0.8, "colsample_bytree": 0.8},
    "svm": {"C": 10.0, "gamma": 0.1, "kernel": "rbf"},
}


@pytest.mark.parametrize("model", MODELS)
def test_evaluate_is_finite_and_reproducible(model):
    r1 = evaluate(model, FAST[model], seed=3)
    r2 = evaluate(model, FAST[model], seed=3)
    assert np.isfinite(r1["rmse"]) and 0 < r1["rmse"] < 40
    assert r1["rmse"] == r2["rmse"]
    assert r1["model_size"] > 0 and r1["wall_time_s"] > 0


@pytest.mark.parametrize("model", MODELS)
def test_evaluate_test_reports_held_out_metrics(model):
    r = evaluate_test(model, FAST[model], seed=0)
    assert np.isfinite(r["test_rmse"]) and r["model_size"] > 0
