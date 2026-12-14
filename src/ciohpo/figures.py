"""Report figures (300 dpi PNG) -> paper/figures/.

Usage:  python -m ciohpo.figures
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import path
from .mo_analysis import pareto_mask
from .models import MODELS
from .searchers import METHODS
from .spaces import get_budget, get_space
from .summarize import load_runs

plt.switch_backend("Agg")  # files only, no windows

INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
STYLE = {  # colour, line style, marker, label
    "grid":   ("#52514e", (0, (4, 2)), "s", "Grid"),
    "random": ("#9a9890", (0, (1.5, 1.5)), "D", "Random"),
    "ga":     ("#2a78d6", "-", "o", "GA"),
    "de":     ("#eb6834", "-", "^", "DE"),
    "pso":    ("#1baf7a", "-", "v", "PSO"),
}
MODEL_NAMES = {"rf": "Random forest", "xgb": "XGBoost", "svm": "SVR"}
WIDTH = 6.5  # inches: full text width on A4 with 1-inch margins

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "lines.linewidth": 1.5,
})


def _save(fig, name: str) -> None:
    out = path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)
    print(f"wrote paper/figures/{name}")


def _legend(fig, methods=METHODS, y=1.02) -> None:
    handles = [plt.Line2D([], [], color=STYLE[m][0], ls=STYLE[m][1], marker=STYLE[m][2], ms=4.5,
                          lw=1.5, label=STYLE[m][3]) for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, y),
               handlelength=2.6, columnspacing=1.6, fontsize=8)


def convergence(runs: pd.DataFrame, ranks: pd.DataFrame) -> None:
    """Fig 1: best-so-far CV RMSE (mean, 95% CI over seeds) and anytime mean rank, per model."""
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.12, "wspace": 0.3})
    for j, model in enumerate(MODELS):
        b = get_budget(model).evaluations
        d = runs[runs["model"] == model]
        ax = axes[0, j]
        ends = {}
        for m in METHODS:
            curves = d[d["method"] == m].pivot(index="eval", columns="seed", values="best_rmse")
            x = curves.index.to_numpy() + 1
            mean = curves.mean(axis=1)
            half = 1.96 * curves.std(axis=1) / np.sqrt(curves.shape[1])
            c, ls, mk, _ = STYLE[m]
            if m in ("ga", "de", "pso"):
                ax.fill_between(x, mean - half, mean + half, color=c, alpha=0.13, lw=0)
            ax.plot(x, mean, color=c, ls=ls, marker=mk, ms=3.5, markevery=max(1, b // 6), zorder=3)
            ends[m] = mean.iloc[-1]
        top = max(d[d["eval"] == round(0.08 * b)].groupby("method")["best_rmse"].mean())
        lo = min(ends.values())
        ax.set_ylim(lo - 0.08 * (top - lo), top)
        ax.set_xlim(1, b * 1.33)  # room inside the panel for the end labels
        ax.set_xticks([t for t in (50, 100, 150) if t <= b])
        # Direct end labels, nudged apart so they never overlap.
        order = sorted(ends, key=ends.get)
        gap = 0.055 * (top - lo)
        placed = []
        for m in order:
            yv = ends[m] if not placed else max(ends[m], placed[-1] + gap)
            placed.append(yv)
            ax.text(b * 1.03, yv, STYLE[m][3], color=INK2, fontsize=7, va="center")
        ax.set_title(f"{MODEL_NAMES[model]} (B = {b})", loc="left")
        if j == 0:
            ax.set_ylabel("Best CV RMSE so far (MPa)")
        r = ranks[ranks["model"] == model]
        axr = axes[1, j]
        for m in METHODS:
            c, ls, mk, _ = STYLE[m]
            axr.plot(r["eval"] + 1, r[m], color=c, ls=ls, marker=mk, ms=3.5, markevery=max(1, b // 6))
        axr.set_ylim(5.3, 0.7)
        axr.set_yticks([1, 2, 3, 4, 5])
        axr.set_xlabel("Evaluations used")
        if j == 0:
            axr.set_ylabel("Mean rank (1 = best)")
    for ax in axes[1]:
        ax.set_xlim(1, ax.get_xlim()[1])
    _legend(fig, y=0.93)
    _save(fig, "fig1_convergence.png")


def selection_bias(scores: pd.DataFrame) -> None:
    """Fig 2: each method's own best CV RMSE (hollow) vs the same settings on fresh folds (filled)."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), gridspec_kw={"wspace": 0.35})
    for ax, model in zip(axes, MODELS):
        s = scores[scores["model"] == model].groupby("method")[["cv_rmse", "fresh_rmse"]].mean()
        for i, m in enumerate(METHODS[::-1]):
            c, _, mk, _ = STYLE[m]
            cv, fr = s.loc[m, "cv_rmse"], s.loc[m, "fresh_rmse"]
            ax.plot([cv, fr], [i, i], color=AXIS, lw=1.5, zorder=1)
            ax.scatter(cv, i, s=34, facecolor="white", edgecolor=c, lw=1.5, marker=mk, zorder=3)
            ax.scatter(fr, i, s=34, color=c, edgecolor="white", lw=0.8, marker=mk, zorder=3)
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels([STYLE[m][3] for m in METHODS[::-1]])
        ax.set_ylim(-0.6, len(METHODS) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(MODEL_NAMES[model], loc="left")
        ax.set_xlabel("RMSE (MPa)")
        lo, hi = s.min().min(), s.max().max()
        ax.set_xlim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    key = [plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec=INK2, label="Search's own best CV RMSE"),
           plt.Line2D([], [], ls="", marker="o", ms=5.5, color=INK2, label="Same setting, fresh CV folds")]
    fig.legend(handles=key, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.97), fontsize=8)
    _save(fig, "fig2_selection_bias.png")


def importance(imp: pd.DataFrame) -> None:
    """Fig 3: permutation-importance share per hyperparameter, global vs near-optimum."""
    colours = {"global": "#184f95", "near-optimum": "#86b6ef"}
    labels = {"global": "Whole space (random-search history)",
              "near-optimum": "Near the optimum (GA/DE/PSO histories)"}
    dims = [get_space(m).dim for m in MODELS]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), gridspec_kw={"wspace": 0.75, "width_ratios": dims})
    for ax, model in zip(axes, MODELS):
        names = get_space(model).names
        y = np.arange(len(names))[::-1]
        for source, off in (("global", 0.19), ("near-optimum", -0.19)):
            v = imp[(imp["model"] == model) & (imp["source"] == source)].set_index("param").loc[names, "perm_share"]
            ax.barh(y + off, v * 100, height=0.36, color=colours[source], edgecolor="white", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("Share of importance (%)")
        ax.grid(axis="y", visible=False)
        ax.set_title(MODEL_NAMES[model], loc="left")
    key = [plt.Rectangle((0, 0), 1, 1, color=colours[s], label=labels[s]) for s in colours]
    fig.legend(handles=key, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98), fontsize=8)
    _save(fig, "fig3_importance.png")


def marginals(marg: pd.DataFrame) -> None:
    """Supplementary: fANOVA-style marginal effect of each hyperparameter (random-search surrogate)."""
    # Shared y-scale per row: a flat panel means the knob barely matters.
    fig, axes = plt.subplots(3, 5, figsize=(WIDTH, 4.6), sharey="row",
                             gridspec_kw={"hspace": 0.75, "wspace": 0.3})
    for i, model in enumerate(MODELS):
        space = get_space(model)
        for j in range(5):
            ax = axes[i, j]
            if j >= space.dim:
                ax.set_visible(False)
                continue
            p = space.params[j]
            d = marg[(marg["model"] == model) & (marg["param"] == p.name)]
            if p.kind == "cat":
                g = d.groupby("value", sort=False)["marginal_rmse"].mean()
                ax.plot(range(len(g)), g.to_numpy(), color="#2a78d6", marker="o", ms=5, lw=0)
                ax.set_xticks(range(len(g)))
                ax.set_xticklabels(g.index)
                ax.set_xlim(-0.6, len(g) - 0.4)
            else:
                ax.plot(d["value"].astype(float), d["marginal_rmse"], color="#2a78d6")
                if p.log:
                    ax.set_xscale("log")
            ax.set_title(p.name, loc="left", fontsize=8, fontweight="normal", color=INK)
            if j == 0:
                ax.set_ylabel(f"{MODEL_NAMES[model]}\nRMSE (MPa)")
    _save(fig, "figS1_marginals.png")


MO_STYLE = {  # A+ arms: colours distinct from GA/DE/PSO
    "nsga2":     ("#6250d6", "-", "o", "NSGA-II"),
    "nsga2_log": ("#e87ba4", "-", "s", "NSGA-II, log crowding"),
    "random":    ("#9a9890", (0, (1.5, 1.5)), "D", "Random search"),
}


def _front(d: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated (RMSE, size) points of one run's archive, sorted by size."""
    F = d[["rmse", "model_size"]].to_numpy(dtype=float)
    return d[pareto_mask(F)].sort_values("model_size")


def multiobjective(mo: pd.DataFrame, base: pd.DataFrame, hv_final: pd.DataFrame, curves: pd.DataFrame) -> None:
    """Fig 4: Pareto fronts on a representative seed (top) and archive hypervolume over evaluations (bottom)."""
    arms = pd.concat([mo, base[base["method"] == "random"]], ignore_index=True)
    size_label = {"rf": "Total tree nodes", "xgb": "Total leaves", "svm": "Support vectors"}
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.9),
                             gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.45, "wspace": 0.32})
    for j, model in enumerate(MODELS):
        # Representative seed: NSGA-II hypervolume closest to the median.
        h = hv_final[(hv_final["model"] == model) & (hv_final["arm"] == "nsga2")].set_index("seed")["hv"]
        seed = int((h - h.median()).abs().idxmin())
        ax = axes[0, j]
        best_so = base[(base["model"] == model) & (base["seed"] == seed)].groupby("method")["rmse"].idxmin()
        so = base.loc[best_so]
        top = so["rmse"].min() + 1.6
        for arm in ("random", "nsga2", "nsga2_log"):
            c, ls, mk, _ = MO_STYLE[arm]
            f = _front(arms[(arms["model"] == model) & (arms["seed"] == seed) & (arms["method"] == arm)])
            f = f[f["rmse"] <= top]
            ax.step(f["model_size"], f["rmse"], where="post", color=c, ls=ls, lw=1.3, zorder=2)
            ax.scatter(f["model_size"], f["rmse"], color=c, marker=mk, s=16, edgecolor="white", lw=0.5, zorder=3)
        ax.scatter(so["model_size"], so["rmse"], marker="x", color=INK, s=22, lw=1.2, zorder=4)
        sizes = arms.loc[arms["model"] == model, "model_size"]
        if sizes.max() / sizes.min() >= 10:  # SVR's support-vector counts span < 2x: keep it linear
            ax.set_xscale("log")
        ax.set_ylim(so["rmse"].min() - 0.15, top)
        ax.set_title(f"{MODEL_NAMES[model]} (seed {seed})", loc="left")
        ax.set_xlabel(size_label[model])
        if j == 0:
            ax.set_ylabel("CV RMSE (MPa)")
        axh = axes[1, j]
        b = get_budget(model).evaluations
        for arm in ("random", "nsga2", "nsga2_log"):
            c, ls, mk, _ = MO_STYLE[arm]
            c_arm = curves[(curves["model"] == model) & (curves["arm"] == arm)]
            piv = c_arm.pivot(index="eval", columns="seed", values="hv")
            x = piv.index.to_numpy() + 1
            mean, half = piv.mean(axis=1), 1.96 * piv.std(axis=1) / np.sqrt(piv.shape[1])
            axh.fill_between(x, mean - half, mean + half, color=c, alpha=0.15, lw=0)
            axh.plot(x, mean, color=c, ls=ls, marker=mk, ms=3.5, markevery=max(1, b // 6))
        lo = curves[(curves["model"] == model) & (curves["eval"] == round(0.1 * b))].groupby("arm")["hv"].mean().min()
        axh.set_ylim(lo, None)
        axh.set_xlim(1, b)
        axh.set_xlabel("Evaluations used")
        if j == 0:
            axh.set_ylabel("Hypervolume")
    handles = [plt.Line2D([], [], color=c, ls=ls, marker=mk, ms=4.5, label=label)
               for c, ls, mk, label in (MO_STYLE[a] for a in ("nsga2", "nsga2_log", "random"))]
    handles.append(plt.Line2D([], [], ls="", marker="x", color=INK, ms=5,
                              label="Best single-objective settings (5 strategies)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.955), fontsize=7.5, handlelength=2.2)
    _save(fig, "fig4_multiobjective.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--mo", default="results/mo")
    args = ap.parse_args()
    runs_dir = path(args.runs)
    runs = load_runs(runs_dir)
    convergence(runs, pd.read_csv(path("results/stats/anytime_ranks.csv")))
    selection_bias(pd.read_csv(runs_dir / "test_scores.csv"))
    imp_dir = path("results/importance")
    importance(pd.read_csv(imp_dir / "importance.csv"))
    marginals(pd.read_csv(imp_dir / "marginals.csv"))
    mo_dir = path("results/mo_analysis")
    if (mo_dir / "hv_final.csv").exists():
        multiobjective(load_runs(path(args.mo)), runs, pd.read_csv(mo_dir / "hv_final.csv"),
                       pd.read_csv(mo_dir / "hv_curves.csv"))


if __name__ == "__main__":
    main()
