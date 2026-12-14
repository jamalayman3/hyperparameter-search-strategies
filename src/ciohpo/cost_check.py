"""Evaluation cost and noise checks used to justify the budgets.

Usage:  python -m ciohpo.cost_check             default vs heavy settings; grouped vs random split
        python -m ciohpo.cost_check --random N  time N random settings per space, project total compute
"""
import argparse

import numpy as np
import pandas as pd

from .config import load_config, path
from .evaluator import evaluate
from .models import DEFAULT_PARAMS, MODELS
from .spaces import get_budget, get_space

N_METHODS = 5

HEAVY_PARAMS = {
    "rf": {"n_estimators": 500, "max_depth": None, "min_samples_split": 2, "max_features": 1.0},
    "xgb": {"n_estimators": 1000, "max_depth": 10, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0},
    "svm": {"C": 1000.0, "gamma": 0.1, "kernel": "rbf"},
}

CASES = [(m, "default", DEFAULT_PARAMS[m], s) for m in MODELS for s in ("group", "random")] + [
    (m, "heavy", HEAVY_PARAMS[m], "group") for m in MODELS
]


def project_compute(n_points: int, workers: int = 12) -> None:
    """Time n random points from each search space and project the full experiment's compute."""
    n_seeds = len(load_config()["seeds"])
    rng = np.random.default_rng(12345)
    rows = []
    for model in MODELS:
        space, budget = get_space(model), get_budget(model)
        res = [evaluate(model, space.decode(u), seed=0) for u in space.sample(rng, n_points)]
        t = np.array([r["wall_time_s"] for r in res])
        n_evals = budget.evaluations * N_METHODS * n_seeds
        rows.append({
            "model": model, "points_sampled": n_points,
            "eval_time_mean_s": t.mean(), "eval_time_p95_s": np.percentile(t, 95), "eval_time_max_s": t.max(),
            "capped_eval_share": np.mean([r["capped_folds"] > 0 for r in res]),
            "budget": budget.evaluations, "total_evaluations": n_evals,
            "serial_hours": n_evals * t.mean() / 3600,
            f"hours_on_{workers}_workers": n_evals * t.mean() / 3600 / workers,
        })
        r = rows[-1]
        print(f"{model:4s} time/eval mean {r['eval_time_mean_s']:5.2f}s  p95 {r['eval_time_p95_s']:5.2f}s  "
              f"max {r['eval_time_max_s']:5.2f}s  | {n_evals:,} evals -> {r['serial_hours']:5.1f} h serial, "
              f"{r[f'hours_on_{workers}_workers']:4.1f} h on {workers} workers")
    total = sum(r["serial_hours"] for r in rows)
    print(f"\nTotal: {total:.1f} h serial, about {total / workers:.1f} h on {workers} parallel workers")
    out = path("results/phase2")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(out / "compute_projection.csv", index=False)
    print(f"Wrote {out / 'compute_projection.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--random", type=int, default=0, help="time this many random points per search space")
    args = ap.parse_args()
    if args.random:
        project_compute(args.random)
        return
    seeds = range(args.seeds)

    rows = []
    for model, label, params, strategy in CASES:
        res = [evaluate(model, params, s, strategy) for s in seeds]
        rmse = np.array([r["rmse"] for r in res])
        t = np.array([r["wall_time_s"] for r in res])
        rows.append({
            "model": model, "setting": label, "split": strategy, "seeds": len(res),
            "cv_rmse_mean": rmse.mean(), "cv_rmse_sd_across_seeds": rmse.std(ddof=1),
            "cv_r2_mean": np.mean([r["r2"] for r in res]),
            "model_size_mean": np.mean([r["model_size"] for r in res]),
            "eval_time_mean_s": t.mean(), "eval_time_max_s": t.max(),
        })
        print(f"{model:4s} {label:8s} {strategy:7s} rmse {rmse.mean():6.2f} +- {rmse.std(ddof=1):.2f}   "
              f"time/eval {t.mean():6.2f}s (max {t.max():.2f}s)")

    out = path("results/phase1")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(out / "cost_check.csv", index=False)
    print(f"\nWrote {out / 'cost_check.csv'}")


if __name__ == "__main__":
    main()
