"""A+ extension analysis: hypervolume statistics, sensitivity checks, budget adequacy, knee points.

Objectives: CV RMSE and log10 model size. A run's front is the non-dominated set of all its evaluations.
Hypervolume uses objectives normalised by the ideal point and the nadir of the pooled front, with
reference point nadir + 0.1 (Ishibuchi et al., 2018). The three arms (NSGA-II, log-crowding NSGA-II,
random search) are compared with Friedman, Wilcoxon-Holm and rank-biserial r.

Usage:  python -m ciohpo.mo_analysis
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats as st

from .config import load_config, path
from .evaluator import evaluate_test
from .models import MODELS
from .searchers import MO_METHODS
from .spaces import get_budget, get_space
from .stats import ALPHA, holm, kendall_w, kendall_w_exact_p, rank_biserial
from .summarize import load_runs

ARMS = (*MO_METHODS, "random")
CHECKPOINTS = (0.25, 0.5, 0.75, 1.0)


def pareto_mask(F: np.ndarray) -> np.ndarray:
    """True for the non-dominated rows of an (n, 2) minimisation problem (first of any exact duplicates)."""
    F = np.asarray(F, dtype=float)
    mask = np.zeros(len(F), dtype=bool)
    best_f2 = np.inf
    for i in np.lexsort((F[:, 1], F[:, 0])):  # by f1, ties by f2
        if F[i, 1] < best_f2:
            mask[i] = True
            best_f2 = F[i, 1]
    return mask


def hypervolume_2d(F: np.ndarray, ref) -> float:
    """Area dominated by the points of F (minimisation) and bounded by the reference point."""
    F = np.asarray(F, dtype=float)
    F = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    if len(F) == 0:
        return 0.0
    P = F[pareto_mask(F)]
    P = P[np.argsort(P[:, 0])]               # f1 ascending, so f2 descending along the front
    right = np.append(P[1:, 0], ref[0])
    return float(np.sum((right - P[:, 0]) * (ref[1] - P[:, 1])))


def objectives(d: pd.DataFrame, scale: str = "log10") -> np.ndarray:
    size = d["model_size"].to_numpy(dtype=float)
    if scale == "log10":
        size = np.log10(np.maximum(size, 1.0))
    return np.column_stack([d["rmse"].to_numpy(dtype=float), size])


def bounds(all_evals: pd.DataFrame, scale: str = "log10", upper: str = "nadir") -> tuple[np.ndarray, np.ndarray]:
    """(ideal, upper) for normalisation. upper = nadir of the pooled front, or the worst observed value."""
    F = objectives(all_evals, scale)
    ideal = F.min(axis=0)
    hi = F[pareto_mask(F)].max(axis=0) if upper == "nadir" else F.max(axis=0)
    return ideal, hi


def run_hv(d: pd.DataFrame, ideal, hi, margin: float, scale: str = "log10", anytime: bool = False):
    """Final HV of one run's archive (or its HV after every evaluation) in normalised space."""
    G = (objectives(d.sort_values("eval"), scale) - ideal) / (hi - ideal)
    ref = (1 + margin, 1 + margin)
    if not anytime:
        return hypervolume_2d(G, ref)
    return np.array([hypervolume_2d(G[: k + 1], ref) for k in range(len(G))])


def hv_stats(final: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    omni, pairs = [], []
    for model in MODELS:
        w = final[final["model"] == model].pivot(index="seed", columns="arm", values="hv")[list(ARMS)]
        chi2, p = st.friedmanchisquare(*[w[a] for a in ARMS])
        ranks = (-w).rank(axis=1).mean()  # rank 1 = largest HV
        omni.append({"model": model, "n_seeds": len(w), "chi2": chi2, "df": len(ARMS) - 1, "p": p,
                     "kendall_w": chi2 / (len(w) * (len(ARMS) - 1)), "significant": p < ALPHA,
                     **{f"rank_{a}": ranks[a] for a in ARMS}, **{f"hv_{a}": w[a].mean() for a in ARMS},
                     **{f"hv_sd_{a}": w[a].std() for a in ARMS}})
        if p >= ALPHA:
            continue
        rows = []
        for a, b in itertools.combinations(ARMS, 2):
            t = st.wilcoxon(w[a], w[b], alternative="two-sided")
            rows.append({"model": model, "a": a, "b": b, "mean_diff": (w[a] - w[b]).mean(),
                         "a_better_seeds": int((w[a] > w[b]).sum()), "W": t.statistic, "p": t.pvalue,
                         "r_rb": rank_biserial(w[a], w[b])})
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"], r["significant"] = ph, ph < ALPHA
            r["verdict"] = (f"{r['a']} > {r['b']}" if r["mean_diff"] > 0 else f"{r['b']} > {r['a']}") \
                if r["significant"] else "n.s."
        pairs += rows
    return pd.DataFrame(omni), pd.DataFrame(pairs)


def consistency(omni: pd.DataFrame) -> dict:
    ranks = omni.set_index("model")[[f"rank_{a}" for a in ARMS]].rank(axis=1, method="first").to_numpy()
    return {"kendall_w": kendall_w(ranks), "p_exact": kendall_w_exact_p(ranks)}


def knee_points(mo: pd.DataFrame, base: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Per seed and baseline method: the smallest NSGA-II model within `tol` MPa of that method's best."""
    rows = []
    names = {m: [f"u_{n}" for n in get_space(m).names] for m in MODELS}
    for (model, seed, ref), b in base.groupby(["model", "seed", "method"]):
        so = b.loc[b["rmse"].idxmin()]
        for arm in MO_METHODS:
            a = mo[(mo["model"] == model) & (mo["seed"] == seed) & (mo["method"] == arm)]
            ok = a[a["rmse"] <= so["rmse"] + tol]
            knee = ok.loc[ok["model_size"].idxmin()] if len(ok) else None
            rows.append({"model": model, "seed": seed, "ref": ref, "arm": arm,
                         "so_rmse": so["rmse"], "so_size": so["model_size"], "arm_best_rmse": a["rmse"].min(),
                         "found": knee is not None,
                         "knee_rmse": knee["rmse"] if knee is not None else np.nan,
                         "knee_size": knee["model_size"] if knee is not None else np.nan,
                         "size_ratio": so["model_size"] / knee["model_size"] if knee is not None else np.nan,
                         "knee_u": tuple(knee[names[model]]) if knee is not None else None})
    return pd.DataFrame(rows)


def _knee_test(key: tuple) -> dict:
    model, seed, u = key
    t = evaluate_test(model, get_space(model).decode(list(u)), int(seed))
    return {"model": model, "seed": seed, "knee_u": u, "knee_test_rmse": t["test_rmse"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mo", default="results/mo")
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results/mo_analysis")
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    cfg = load_config()["multi_objective"]
    out = path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mo = load_runs(path(args.mo))
    base = load_runs(path(args.runs))
    # Paired analysis: keep only seeds finished by every model and arm.
    per_seed = mo.groupby("seed").apply(lambda g: len(g[["model", "method"]].drop_duplicates()), include_groups=False)
    seeds = per_seed[per_seed == len(MODELS) * len(MO_METHODS)].index
    if len(seeds) < len(load_config()["seeds"]):
        print(f"WARNING: only {len(seeds)} complete seeds so far; partial analysis\n")
    mo, base = mo[mo["seed"].isin(seeds)], base[base["seed"].isin(seeds)]
    everything = pd.concat([base, mo], ignore_index=True)
    arms = pd.concat([mo, base[base["method"] == cfg["baseline_arm"]]], ignore_index=True)
    arms = arms.rename(columns={"method": "arm"})

    # (label, size scale, upper bound, margin): the main analysis, then sensitivity checks.
    variants = [("main", cfg["hv"]["size_scale"], "nadir", cfg["hv"]["reference_margin"])]
    variants += [(f"margin_{m}", cfg["hv"]["size_scale"], "nadir", m) for m in cfg["hv"]["sensitivity_margins"]]
    variants += [("linear_size", "linear", "nadir", cfg["hv"]["reference_margin"]),
                 ("worst_observed", cfg["hv"]["size_scale"], "worst", cfg["hv"]["reference_margin"])]
    sens, final_main, curves = [], None, []
    for label, scale, upper, margin in variants:
        rows = []
        for model in MODELS:
            ideal, hi = bounds(everything[everything["model"] == model], scale, upper)
            for (arm, seed), d in arms[arms["model"] == model].groupby(["arm", "seed"]):
                rows.append({"model": model, "arm": arm, "seed": seed, "hv": run_hv(d, ideal, hi, margin, scale)})
                if label == "main":
                    hv = run_hv(d, ideal, hi, margin, scale, anytime=True)
                    curves.append(pd.DataFrame({"model": model, "arm": arm, "seed": seed,
                                                "eval": np.arange(len(hv)), "hv": hv}))
        final = pd.DataFrame(rows)
        omni, pairs = hv_stats(final)
        if label == "main":
            final_main, omni_main, pairs_main = final, omni, pairs
        sens.append(omni.assign(variant=label))
    curves = pd.concat(curves, ignore_index=True)

    # Context only (brief 7.4): hypervolume of each baseline method's archive.
    disc = []
    for model in MODELS:
        ideal, hi = bounds(everything[everything["model"] == model])
        for (meth, seed), d in base[base["model"] == model].groupby(["method", "seed"]):
            disc.append({"model": model, "method": meth, "seed": seed,
                         "hv": run_hv(d, ideal, hi, cfg["hv"]["reference_margin"])})
    disc = pd.DataFrame(disc).groupby(["model", "method"])["hv"].agg(["mean", "std"]).reset_index()

    # Budget adequacy: hypervolume checkpoints, last-quarter gain, per-fit cost.
    folds = load_config()["cv"]["n_splits"]
    adequacy = []
    for (model, arm), c in curves.groupby(["model", "arm"]):
        b = get_budget(model).evaluations
        piv = c.pivot(index="eval", columns="seed", values="hv")
        d = arms[(arms["model"] == model) & (arms["arm"] == arm)]
        row = {"model": model, "arm": arm, "B": b, "fit_s": d["wall_time_s"].mean() / folds,
               "run_min": d.groupby("seed")["elapsed_s"].max().mean() / 60,
               "final_hv_sd": piv.iloc[-1].std()}
        for cp in CHECKPOINTS:
            row[f"hv_at_{int(cp * 100)}"] = piv.iloc[round(cp * b) - 1].mean()
        row["gain_last_quarter"] = (piv.iloc[-1] - piv.iloc[round(0.75 * b) - 1]).mean()
        adequacy.append(row)
    adequacy = pd.DataFrame(adequacy)

    # Knee points, with the test RMSE of the reference setting and of the knee.
    knees = knee_points(mo, base, cfg["knee_tolerance_mpa"])
    keys = sorted({(r.model, r.seed, r.knee_u) for r in knees.itertuples() if r.knee_u is not None})
    with ProcessPoolExecutor(max_workers=8) as pool:
        tests = pd.DataFrame(list(pool.map(_knee_test, keys, chunksize=4)))
    knees = knees.merge(tests, on=["model", "seed", "knee_u"], how="left").drop(columns="knee_u")
    so_test = pd.read_csv(path(args.runs) / "test_scores.csv")[["model", "method", "seed", "test_rmse"]]
    knees = knees.merge(so_test.rename(columns={"method": "ref", "test_rmse": "so_test_rmse"}),
                        on=["model", "ref", "seed"], how="left")
    found = knees[knees["found"]]
    knee_summary = knees.groupby(["model", "ref", "arm"]).agg(
        found=("found", "mean"), so_rmse=("so_rmse", "mean"), so_size=("so_size", "median")).join(
        found.groupby(["model", "ref", "arm"]).agg(
            knee_size=("knee_size", "median"), size_ratio_median=("size_ratio", "median"),
            size_ratio_q1=("size_ratio", lambda s: s.quantile(0.25)),
            size_ratio_q3=("size_ratio", lambda s: s.quantile(0.75)),
            so_test_rmse=("so_test_rmse", "mean"), knee_test_rmse=("knee_test_rmse", "mean"))).reset_index()

    final_main.to_csv(out / "hv_final.csv", index=False)
    curves.to_csv(out / "hv_curves.csv", index=False)
    omni_main.to_csv(out / "hv_friedman.csv", index=False)
    pairs_main.to_csv(out / "hv_wilcoxon_holm.csv", index=False)
    pd.concat(sens, ignore_index=True).to_csv(out / "hv_sensitivity.csv", index=False)
    pd.DataFrame([consistency(omni_main)]).to_csv(out / "hv_consistency.csv", index=False)
    disc.to_csv(out / "hv_baselines.csv", index=False)
    adequacy.to_csv(out / "budget_check.csv", index=False)
    knees.to_csv(out / "knees.csv", index=False)
    knee_summary.to_csv(out / "knee_summary.csv", index=False)

    with pd.option_context("display.width", 220, "display.precision", 4, "display.max_columns", 30):
        print(f"== HV Friedman per model (main: log10 size, r = nadir + {cfg['hv']['reference_margin']})\n"
              f"{omni_main.to_string(index=False)}\n")
        print(f"== Wilcoxon-Holm (r_rb > 0: a has the larger HV)\n{pairs_main.to_string(index=False)}\n")
        print(f"== Cross-model consistency of HV rankings: {consistency(omni_main)}\n")
        s = pd.concat(sens)[["variant", "model", "p", "kendall_w"] + [f"rank_{a}" for a in ARMS]]
        print(f"== Reference-point / scale sensitivity\n{s.to_string(index=False)}\n")
        print(f"== Budget adequacy\n{adequacy.to_string(index=False)}\n")
        print(f"== Baseline archives (discussion only)\n{disc.to_string(index=False)}\n")
        print(f"== Knee points (tolerance {cfg['knee_tolerance_mpa']} MPa)\n{knee_summary.to_string(index=False)}")
    print(f"\nWrote results to {out}")


if __name__ == "__main__":
    main()
