"""Run health checks, budget-adequacy table and convergence plot.

Usage:  python -m ciohpo.summarize [--runs results/runs]
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

from .config import load_config, path
from .models import MODELS
from .searchers import METHODS
from .spaces import get_budget

plt.switch_backend("Agg")  # files only, no windows


def load_runs(runs_dir) -> pd.DataFrame:
    files = sorted(runs_dir.glob("*/*_seed*.csv"))
    if not files:
        raise FileNotFoundError(f"no run files under {runs_dir}")
    return pd.concat([pd.read_csv(f, dtype={"config_hash": str}) for f in files], ignore_index=True)


def check(df: pd.DataFrame) -> list[str]:
    problems = []
    if df["config_hash"].nunique() > 1:
        problems.append(f"runs come from {df['config_hash'].nunique()} different configs")
    for (model, method, seed), g in df.groupby(["model", "method", "seed"]):
        b = get_budget(model).evaluations
        if len(g) != b or list(g["eval"]) != list(range(b)):
            problems.append(f"{model}/{method}/seed {seed}: {len(g)} evaluations, expected {b}")
        if g["rmse"].isna().any():
            problems.append(f"{model}/{method}/seed {seed}: missing RMSE values")
    return problems


def table(df: pd.DataFrame) -> pd.DataFrame:
    runs = df.groupby(["model", "method", "seed"]).agg(
        best_rmse=("rmse", "min"), run_min=("elapsed_s", lambda s: s.iloc[-1] / 60),
        capped=("capped_folds", lambda s: (s > 0).mean()))
    t = runs.groupby(["model", "method"]).agg(
        runs=("best_rmse", "size"), best_rmse_mean=("best_rmse", "mean"), best_rmse_sd=("best_rmse", "std"),
        best_rmse_min=("best_rmse", "min"), run_minutes=("run_min", "mean"), capped_share=("capped", "mean"))
    order = {m: i for i, m in enumerate(METHODS)}
    return t.reset_index().sort_values(["model", "method"], key=lambda c: c.map(order) if c.name == "method" else c)


CHECKPOINTS = (0.25, 0.5, 0.75, 1.0)


def budget_table(df: pd.DataFrame) -> pd.DataFrame:
    """Budget adequacy per (model, method): per-fit cost, progress over B, and when random is matched."""
    folds = load_config()["cv"]["n_splits"]
    random_final = df[df["method"] == "random"].groupby(["model", "seed"])["best_rmse"].min()
    rows = []
    for (model, method), d in df.groupby(["model", "method"]):
        b = get_budget(model).evaluations
        curves = d.pivot(index="eval", columns="seed", values="best_rmse")
        row = {"model": model, "method": method, "B": b,
               "fit_s": d["wall_time_s"].mean() / folds,
               "fit_s_p95": d["wall_time_s"].quantile(0.95) / folds,
               "run_min": d.groupby("seed")["elapsed_s"].max().mean() / 60}
        for c in CHECKPOINTS:
            row[f"best_at_{int(c * 100)}"] = curves.iloc[round(c * b) - 1].mean()
        row["gain_last_quarter"] = (curves.iloc[round(0.75 * b) - 1] - curves.iloc[-1]).mean()
        if (model, curves.columns[0]) in random_final.index:
            fracs = []
            for seed in curves.columns:
                hit = curves.index[curves[seed] <= random_final[(model, seed)]]
                fracs.append((hit[0] + 1) / b if len(hit) else float("inf"))
            row["to_match_random"] = float(pd.Series(fracs).median())
        rows.append(row)
    order = {m: i for i, m in enumerate(METHODS)}
    out = pd.DataFrame(rows)
    return out.sort_values(["model", "method"], key=lambda c: c.map(order) if c.name == "method" else c)


def plot(df: pd.DataFrame, file) -> None:
    models = [m for m in MODELS if m in set(df["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        d = df[df["model"] == model]
        present = [m for m in METHODS if m in set(d["method"])] + sorted(set(d["method"]) - set(METHODS))
        for method in present:  # baselines in their usual order, then any others (e.g. NSGA-II arms)
            m = d[d["method"] == method]
            if len(m):
                curve = m.groupby("eval")["best_rmse"].mean()
                ax.plot(curve.index + 1, curve.values, label=method, lw=1.6)
        ax.set_title(f"{model} (budget {get_budget(model).evaluations})")
        ax.set_xlabel("evaluations used")
        ax.set_ylabel("best CV RMSE so far (MPa), mean over seeds")
        ax.grid(alpha=0.3)
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(file, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    runs_dir = path(ap.parse_args().runs)
    df = load_runs(runs_dir)

    problems = check(df)
    print("Checks:", "all passed" if not problems else "")
    for p in problems:
        print("  PROBLEM:", p)

    t = table(df)
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print("\n" + t.to_string(index=False))
    t.to_csv(runs_dir / "summary.csv", index=False)

    b = budget_table(df)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\nBudget adequacy\n" + b.to_string(index=False))
    b.to_csv(runs_dir / "budget_check.csv", index=False)

    plot(df, runs_dir / "convergence.png")
    print(f"\nWrote summary.csv, budget_check.csv and convergence.png to {runs_dir}")


if __name__ == "__main__":
    main()
