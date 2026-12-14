# Does the Hyperparameter Search Strategy Matter?

A controlled benchmark of five hyperparameter search strategies (**grid search, random search, a genetic algorithm, differential evolution and particle swarm optimisation**) for tuning three regression models (**random forest, XGBoost and SVR**) on the UCI Concrete Compressive Strength dataset.

Every strategy gets exactly the same budget of cross-validated evaluations, and every comparison is repeated over **20 paired seeds** so the differences can be tested statistically rather than eyeballed. An extension adds **multi-objective search with NSGA-II** (plus a log-scaled crowding-distance variant) to trade prediction error against model size.

![Convergence of the five strategies](paper/figures/fig1_convergence.png)

## Key results

Mean rank of each strategy across 20 seeds (lower is better, cross-validated error):

| Model | Grid | Random | GA | DE | PSO |
|---|---|---|---|---|---|
| Random forest | 4.95 | 3.70 | 2.73 | 1.95 | **1.68** |
| XGBoost | 4.45 | 4.05 | **1.75** | 2.80 | 1.95 |
| SVR | 3.25 | 4.15 | 2.65 | 2.60 | **2.35** |
| All models | 4.22 | 3.97 | 2.38 | 2.45 | **1.99** |

- The differences are statistically significant for all three models (Friedman test, p < 0.01; Kendall's W from 0.21 to 0.72).
- The population-based methods (PSO, GA, DE) consistently beat grid and random search under the same evaluation budget.
- Pairwise comparisons use Wilcoxon signed-rank tests with Holm correction, plus rank-biserial effect sizes (`results/stats/`).
- Best settings are re-scored on fresh CV folds and on the held-out test set to measure selection bias (optimism).

## What is in the code

- **Budget enforcer** (`objective.py`) so every strategy gets exactly the same number of evaluations
- **Five search strategies + NSGA-II** implemented on one shared search-space decoder (`searchers.py`, `spaces.py`)
- **Parallel, resumable experiment runner** (`run.py`)
- **Statistics:** Friedman, Wilcoxon-Holm, effect sizes, cross-model consistency (`stats.py`)
- **Hyperparameter importance** from the search histories (`importance.py`)
- **Multi-objective analysis:** hypervolume statistics, sensitivity and knee points (`mo_analysis.py`)
- **81 pytest tests** (`tests/`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest -q
```

## Reproduce

```bash
python -m ciohpo.reproduce              # every step, in order (about 6 h on 8 cores)
python -m ciohpo.reproduce --analysis   # rebuild every table and figure from saved logs (about 10 min)
```

Individual steps:

```bash
python -m ciohpo.download      # fetch the dataset from UCI and verify its checksum
python -m ciohpo.data          # clean and split
python -m ciohpo.cost_check    # cost per evaluation and seed-to-seed noise
python -m ciohpo.run           # 3 models x 5 strategies x 20 seeds
python -m ciohpo.test_eval     # re-score best settings on fresh folds and the test set
python -m ciohpo.stats         # statistical comparison
python -m ciohpo.importance    # hyperparameter importance
python -m ciohpo.run --methods nsga2 nsga2_log --out results/mo   # multi-objective extension
python -m ciohpo.mo_analysis   # hypervolume analysis
python -m ciohpo.figures       # figures -> paper/figures/
```

## Layout

```
config.yaml          every experimental setting
src/ciohpo/          package (data, models, spaces, searchers, runner, statistics, figures)
tests/               pytest suite
data/                UCI dataset and its readme
results/             summaries, statistics, importance and multi-objective analysis
paper/figures/       figures
```

## Tech
Python · scikit-learn · XGBoost · NumPy · pandas · SciPy · pytest

## Data licence
Concrete Compressive Strength data © Prof. I-Cheng Yeh. Yeh, I.-C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research, 28*(12), 1797–1808.
