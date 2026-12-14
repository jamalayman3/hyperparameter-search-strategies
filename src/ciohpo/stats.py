"""Statistical comparison of the five search methods (brief section 6).

Per model, with seeds as blocks: Friedman test and Kendall's W; where significant, pairwise Wilcoxon
signed-rank tests with Holm correction and rank-biserial r. Across models: Kendall's W of the rankings.

Usage:  python -m ciohpo.stats [--metric cv|fresh|test|optimism]
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy import stats as st

from .config import path
from .models import MODELS
from .searchers import METHODS
from .summarize import load_runs

ALPHA = 0.05
_ORDER = {m: i for i, m in enumerate(METHODS)}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[idx]))
        adjusted[idx] = running
    return adjusted


def rank_biserial(a, b) -> float:
    """Matched-pairs rank-biserial correlation for a - b, in [-1, 1]; negative means a is lower."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = st.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def friedman(wide: pd.DataFrame) -> dict:
    """Friedman test on a blocks x treatments table (rows = seeds, columns = methods; lower = better)."""
    n, k = wide.shape
    chi2, p = st.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    ranks = wide.rank(axis=1)  # rank 1 = lowest RMSE within the seed
    return {"n": n, "k": k, "chi2": float(chi2), "p": float(p),
            "kendall_w": float(chi2 / (n * (k - 1))),  # tie-corrected, because chi2 is
            "mean_ranks": ranks.mean().to_dict()}


def kendall_w(rank_matrix) -> float:
    """Kendall's coefficient of concordance for m raters (rows) ranking k items (columns), no ties."""
    r = np.asarray(rank_matrix, dtype=float)
    m, k = r.shape
    s = ((r.sum(axis=0) - m * (k + 1) / 2) ** 2).sum()
    return float(12 * s / (m ** 2 * (k ** 3 - k)))


def kendall_w_exact_p(rank_matrix) -> float:
    """Exact permutation p-value for Kendall's W (first row held fixed, all other rows permuted)."""
    r = np.asarray(rank_matrix, dtype=float)
    observed = kendall_w(r)
    perms = np.array(list(itertools.permutations(r[0])))
    hits = total = 0
    for rest in itertools.product(range(len(perms)), repeat=r.shape[0] - 1):
        w = kendall_w(np.vstack([r[0], perms[list(rest)]]))
        hits += w >= observed - 1e-12
        total += 1
    return hits / total


def best_per_run(runs: pd.DataFrame, test: pd.DataFrame | None, metric: str) -> pd.DataFrame:
    """One row per (model, method, seed): the run's best CV RMSE (or its test RMSE) and its run time."""
    per_run = runs.groupby(["model", "method", "seed"]).agg(
        cv=("rmse", "min"), minutes=("elapsed_s", lambda s: s.iloc[-1] / 60)).reset_index()
    if metric in ("test", "fresh"):
        col = f"{metric}_rmse"
        per_run = per_run.merge(test[["model", "method", "seed", col]], on=["model", "method", "seed"])
        per_run["value"] = per_run[col]
    elif metric == "optimism":
        # Optimism: fresh-fold RMSE minus the search's own best CV RMSE.
        per_run = per_run.merge(test[["model", "method", "seed", "fresh_rmse"]], on=["model", "method", "seed"])
        per_run["value"] = per_run["fresh_rmse"] - per_run["cv"]
    else:
        per_run["value"] = per_run["cv"]
    return per_run


def wide_table(per_run: pd.DataFrame, model: str) -> pd.DataFrame:
    w = per_run[per_run["model"] == model].pivot(index="seed", columns="method", values="value")
    return w[list(METHODS)]


def descriptives(per_run: pd.DataFrame) -> pd.DataFrame:
    d = per_run.groupby(["model", "method"]).agg(
        mean=("value", "mean"), sd=("value", "std"), median=("value", "median"),
        minutes_mean=("minutes", "mean"), minutes_sd=("minutes", "std")).reset_index()
    ranks = []
    for model in MODELS:
        if model in set(per_run["model"]):
            mr = wide_table(per_run, model).rank(axis=1).mean()
            ranks += [{"model": model, "method": m, "mean_rank": v} for m, v in mr.items()]
    d = d.merge(pd.DataFrame(ranks), on=["model", "method"])
    return d.sort_values(["model", "method"], key=lambda c: c.map(_ORDER) if c.name == "method" else c)


def omnibus_and_posthoc(per_run: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    omni, pairs = [], []
    for model in MODELS:
        if model not in set(per_run["model"]):
            continue
        w = wide_table(per_run, model)
        f = friedman(w)
        omni.append({"model": model, "n_seeds": f["n"], "chi2": f["chi2"], "df": f["k"] - 1, "p": f["p"],
                     "kendall_w": f["kendall_w"], "significant": f["p"] < ALPHA})
        if f["p"] >= ALPHA:
            continue
        rows = []
        for a, b in itertools.combinations(METHODS, 2):
            diff = w[a] - w[b]
            test = st.wilcoxon(w[a], w[b], alternative="two-sided")
            rows.append({"model": model, "a": a, "b": b, "mean_diff": diff.mean(), "median_diff": diff.median(),
                         "a_better_seeds": int((diff < 0).sum()), "W": float(test.statistic),
                         "p": float(test.pvalue), "r_rb": rank_biserial(w[a], w[b])})
        adj = holm([r["p"] for r in rows])
        for r, p_holm in zip(rows, adj):
            r["p_holm"] = float(p_holm)
            r["significant"] = p_holm < ALPHA
            r["verdict"] = (f"{r['a']} < {r['b']}" if r["mean_diff"] < 0 else f"{r['b']} < {r['a']}") \
                if r["significant"] else "n.s."
        pairs += rows
    return pd.DataFrame(omni), pd.DataFrame(pairs)


def consistency(per_run: pd.DataFrame, pairs: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Do the three models rank the five methods the same way?"""
    models = [m for m in MODELS if m in set(per_run["model"])]
    mean_ranks = pd.DataFrame({m: wide_table(per_run, m).rank(axis=1).mean() for m in models}).T
    order_ranks = mean_ranks.rank(axis=1, method="first")  # 1..5 within each model
    overall = {"models": len(models), "kendall_w": kendall_w(order_ranks.to_numpy()),
               "p_exact": kendall_w_exact_p(order_ranks.to_numpy())}
    tau_rows = []
    for x, y in itertools.combinations(models, 2):
        t = st.kendalltau(mean_ranks.loc[x], mean_ranks.loc[y])
        tau_rows.append({"model_a": x, "model_b": y, "kendall_tau": float(t.statistic), "p": float(t.pvalue)})
    # Which pairwise conclusions hold in which model?
    verdicts = pairs.pivot_table(index=["a", "b"], columns="model", values="verdict", aggfunc="first")
    verdicts = verdicts.reindex(columns=models)

    def agreement(row):
        v = row.dropna().tolist()
        if len(set(v)) == 1:
            return "all three agree" if len(v) == len(models) else "agree where tested"
        return "disagree" if len({x for x in v if x != "n.s."}) > 1 else "partial"
    verdicts["agreement"] = verdicts.apply(agreement, axis=1)
    ranks_table = mean_ranks.copy()
    ranks_table.loc["all models (pooled seeds)"] = pd.concat(
        [wide_table(per_run, m).rank(axis=1) for m in models]).mean()
    return overall, pd.DataFrame(tau_rows), verdicts.reset_index(), ranks_table


def anytime_ranks(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean rank (1 = best) of each method's best-so-far CV RMSE after every evaluation."""
    out = []
    for model, d in runs.groupby("model"):
        cube = d.pivot_table(index=["seed", "eval"], columns="method", values="best_rmse")[list(METHODS)]
        r = cube.rank(axis=1).groupby(level="eval").mean()
        r["model"] = model
        out.append(r.reset_index())
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--metric", choices=["cv", "fresh", "test", "optimism"], default="cv",
                    help="cv = the search's own best CV RMSE (primary); fresh = that setting re-scored on new "
                         "CV folds; test = held-out test RMSE; optimism = fresh - cv (selection bias)")
    ap.add_argument("--out", default="results/stats")
    args = ap.parse_args()
    runs_dir, out = path(args.runs), path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(runs_dir)
    test = pd.read_csv(runs_dir / "test_scores.csv") if args.metric != "cv" else None
    per_run = best_per_run(runs, test, args.metric)
    desc = descriptives(per_run)
    omni, pairs = omnibus_and_posthoc(per_run)
    overall, taus, verdicts, ranks_table = consistency(per_run, pairs)

    p = args.metric + "_"
    desc.to_csv(out / f"{p}descriptives.csv", index=False)
    omni.to_csv(out / f"{p}friedman.csv", index=False)
    pairs.to_csv(out / f"{p}wilcoxon_holm.csv", index=False)
    taus.to_csv(out / f"{p}consistency_tau.csv", index=False)
    verdicts.to_csv(out / f"{p}consistency_verdicts.csv", index=False)
    ranks_table.to_csv(out / f"{p}mean_ranks.csv")
    pd.DataFrame([overall]).to_csv(out / f"{p}consistency_w.csv", index=False)
    if args.metric == "cv":
        anytime_ranks(runs).to_csv(out / "anytime_ranks.csv", index=False)

    with pd.option_context("display.width", 200, "display.precision", 4):
        label = {"cv": "best CV RMSE", "fresh": "best setting re-scored on fresh CV folds",
                 "test": "test RMSE of each run's best setting",
                 "optimism": "fresh-fold RMSE minus the search's own best CV RMSE"}[args.metric]
        print(f"== Descriptives ({label}, MPa; minutes per run)\n{desc.to_string(index=False)}\n")
        print(f"== Friedman per model\n{omni.to_string(index=False)}\n")
        print(f"== Wilcoxon signed-rank, Holm-corrected (mean_diff = a - b; r_rb < 0 means a better)\n"
              f"{pairs.to_string(index=False)}\n")
        print(f"== Mean ranks (1 = best)\n{ranks_table.round(2).to_string()}\n")
        print(f"== Cross-model consistency: Kendall's W = {overall['kendall_w']:.3f} "
              f"(exact p = {overall['p_exact']:.3f}) over {overall['models']} models")
        print(f"{taus.to_string(index=False)}\n\n{verdicts.to_string(index=False)}")
    print(f"\nWrote {p}*.csv to {out}")


if __name__ == "__main__":
    main()
