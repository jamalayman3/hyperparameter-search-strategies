"""One evaluation = a k-fold CV of one setting on the training set.

The test set is only used by evaluate_test(), after the search.
"""
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from .data import cv_splits, load_dataset
from .models import build_model, model_size


def evaluate(model: str, params: dict, seed: int, strategy: str | None = None) -> dict:
    """Mean CV metrics for one setting: rmse (the fitness), mae, r2, model_size, fit time, capped SVR folds."""
    data = load_dataset(strategy)
    X, y = data.X_train, data.y_train
    rmse, mae, r2, size = [], [], [], []
    elapsed, capped = 0.0, 0
    for tr, va in cv_splits(data.groups_train, seed, strategy):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            t0 = time.perf_counter()
            est = build_model(model, params, seed).fit(X[tr], y[tr])
            pred = est.predict(X[va])
            elapsed += time.perf_counter() - t0
        capped += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        rmse.append(root_mean_squared_error(y[va], pred))
        mae.append(mean_absolute_error(y[va], pred))
        r2.append(r2_score(y[va], pred))
        size.append(model_size(model, est))
    return {
        "rmse": float(np.mean(rmse)),
        "rmse_fold_sd": float(np.std(rmse)),
        "mae": float(np.mean(mae)),
        "r2": float(np.mean(r2)),
        "model_size": float(np.mean(size)),
        "wall_time_s": elapsed,
        "capped_folds": int(capped),
    }


def evaluate_test(model: str, params: dict, seed: int, strategy: str | None = None) -> dict:
    """Refit on the full training set and score once on the held-out test set (final reporting only)."""
    data = load_dataset(strategy)
    est = build_model(model, params, seed).fit(data.X_train, data.y_train)
    pred = est.predict(data.X_test)
    return {
        "test_rmse": float(root_mean_squared_error(data.y_test, pred)),
        "test_mae": float(mean_absolute_error(data.y_test, pred)),
        "test_r2": float(r2_score(data.y_test, pred)),
        "model_size": model_size(model, est),
    }
