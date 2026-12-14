"""Hyperparameter importance from the search histories.

A random-forest surrogate maps settings to CV RMSE. Permutation importance is measured on held-out
seeds, for random search (whole space) and for GA/DE/PSO (near the optimum); fANOVA-style main
effects are computed for random search.

Usage:  python -m ciohpo.importance
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from .config import path
from .models import MODELS
from .spaces import get_space
from .summarize import load_runs

SOURCES = {"global": ["random"], "near-optimum": ["ga", "de", "pso"]}
GRID_POINTS = 25          # values per hyperparameter for the marginal curves
MC_POINTS = 2000          # uniform background sample for the fANOVA-style marginals


def surrogate(seed: int = 0) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1)


def heldout_importance(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> tuple[pd.DataFrame, float]:
    """Permutation importance (increase in MSE when a column is shuffled) on held-out seeds."""
    scores, preds = [], pd.Series(index=y.index, dtype=float)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        f = surrogate(k).fit(X.iloc[tr], y.iloc[tr])
        preds.iloc[te] = f.predict(X.iloc[te])
        pi = permutation_importance(f, X.iloc[te], y.iloc[te], n_repeats=10, random_state=k,
                                    scoring="neg_mean_squared_error")
        scores.append(pi.importances_mean)
    s = np.array(scores)
    out = pd.DataFrame({"param": X.columns, "perm_mean": s.mean(axis=0), "perm_sd": s.std(axis=0)})
    out["perm_share"] = out["perm_mean"].clip(lower=0) / out["perm_mean"].clip(lower=0).sum()
    return out, float(r2_score(y, preds))


def main_effects(f, dim: int, names: list[str], rng) -> tuple[pd.Series, dict]:
    """fANOVA-style main effects: Var_v[ E_x[f(x | x_i = v)] ] / Var_x[f(x)] over the unit cube."""
    base = rng.random((MC_POINTS, dim))
    total_var = f.predict(base).var()
    grid = (np.arange(GRID_POINTS) + 0.5) / GRID_POINTS
    fractions, curves = {}, {}
    for i, name in enumerate(names):
        marg = []
        for v in grid:
            x = base.copy()
            x[:, i] = v
            marg.append(f.predict(x).mean())
        marg = np.array(marg)
        fractions[name] = marg.var() / total_var
        curves[name] = marg
    return pd.Series(fractions), {"grid": grid, **curves}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    args = ap.parse_args()
    runs = load_runs(path(args.runs))
    out = path("results/importance")
    out.mkdir(parents=True, exist_ok=True)

    rows, marg_rows = [], []
    for model in MODELS:
        space = get_space(model)
        cols = [f"u_{n}" for n in space.names]
        for source, methods in SOURCES.items():
            d = runs[(runs["model"] == model) & runs["method"].isin(methods)]
            X = d[cols].set_axis(space.names, axis=1).reset_index(drop=True)
            y, groups = d["rmse"].reset_index(drop=True), d["seed"].reset_index(drop=True)
            imp, r2 = heldout_importance(X, y, groups)
            imp.insert(0, "source", source)
            imp.insert(0, "model", model)
            imp["surrogate_r2"] = r2
            imp["n_evals"] = len(d)
            if source == "global":
                f = surrogate().fit(X.to_numpy(), y)
                frac, curves = main_effects(f, space.dim, space.names, np.random.default_rng(0))
                imp["fanova_main"] = imp["param"].map(frac)
                for p in space.params:
                    for u, m in zip(curves["grid"], curves[p.name]):
                        marg_rows.append({"model": model, "param": p.name, "u": u,
                                          "value": p.decode(u), "marginal_rmse": m})
            rows.append(imp)

    imp = pd.concat(rows, ignore_index=True)
    imp.to_csv(out / "importance.csv", index=False)
    pd.DataFrame(marg_rows).to_csv(out / "marginals.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(imp.to_string(index=False))
    print(f"\nWrote importance.csv and marginals.csv to {out}")


if __name__ == "__main__":
    main()
