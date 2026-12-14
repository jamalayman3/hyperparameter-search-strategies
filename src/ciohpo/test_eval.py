"""Re-score each run's best setting outside the search: on fresh CV folds and on the test set.

Optimism (selection bias) = fresh_rmse - cv_rmse.

Usage:  python -m ciohpo.test_eval
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import path
from .evaluator import evaluate, evaluate_test
from .spaces import get_space

FRESH_REPEATS = 5
FRESH_SEED_OFFSET = 1000  # never overlaps the run seeds (0-19)


def best_row(file) -> dict:
    """The run's best evaluation (first one, if several share the lowest CV RMSE)."""
    df = pd.read_csv(file, dtype={"config_hash": str})
    return df.loc[df["rmse"].idxmin()].to_dict()


def score(row: dict) -> dict:
    model, seed = row["model"], int(row["seed"])
    space = get_space(model)
    # Decode the logged point, so the refit uses exactly the searched setting.
    params = space.decode([row[f"u_{n}"] for n in space.names])
    t = evaluate_test(model, params, seed)
    fresh = [evaluate(model, params, FRESH_SEED_OFFSET + 100 * seed + r)["rmse"] for r in range(FRESH_REPEATS)]
    return {"model": model, "method": row["method"], "seed": seed, "best_eval": int(row["eval"]),
            "cv_rmse": row["rmse"], "fresh_rmse": float(np.mean(fresh)), "fresh_rmse_sd": float(np.std(fresh)),
            "cv_model_size": row["model_size"], **t, **{f"hp_{k}": v for k, v in params.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    runs = path(args.runs)
    rows = [best_row(f) for f in sorted(runs.glob("*/*_seed*.csv"))]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out = pd.DataFrame(list(pool.map(score, rows, chunksize=4)))
    out = out.sort_values(["model", "method", "seed"]).reset_index(drop=True)
    out.to_csv(runs / "test_scores.csv", index=False)
    print(f"Scored {len(out)} best settings on the test set in {time.perf_counter() - t0:.0f} s "
          f"-> {runs / 'test_scores.csv'}")
    print(out.groupby(["model", "method"])[["cv_rmse", "fresh_rmse", "test_rmse"]]
          .agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
