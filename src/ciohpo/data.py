"""Load, clean and split the concrete data.

A fixed test set is held out once. Search uses k-fold CV on the training set, grouped by mix,
with the folds fixed by the run seed so every method sees the same folds.

Usage:  python -m ciohpo.data
"""
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split

from .config import load_config, path

# Column names, in the order of Concrete_Data.xls.
COLUMNS = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_agg", "fine_agg", "age", "strength"]
MIX_COLUMNS = COLUMNS[:7]  # the recipe: identical amounts of all 7 ingredients = the same mix
TARGET = "strength"


def feature_columns() -> list[str]:
    age = "log_age" if load_config()["dataset"]["log_age"] else "age"
    return [*MIX_COLUMNS, age]


def load_raw() -> pd.DataFrame:
    xls = path(load_config()["dataset"]["raw_dir"]) / "Concrete_Data.xls"
    if not xls.exists():
        raise FileNotFoundError(f"{xls} not found - run: python -m ciohpo.download")
    df = pd.read_excel(xls, engine="calamine")
    if df.shape != (1030, 9):
        raise ValueError(f"Unexpected raw shape {df.shape}, expected (1030, 9)")
    df.columns = COLUMNS
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates, tag each row with its mix id, optionally log-transform age."""
    cfg = load_config()["dataset"]
    df = df.copy()
    if cfg["drop_exact_duplicates"]:
        df = df.drop_duplicates().reset_index(drop=True)
    # Round first so float noise cannot split one recipe into two mixes.
    df["mix_id"] = df[MIX_COLUMNS].round(2).groupby(MIX_COLUMNS, sort=True).ngroup()
    if cfg["log_age"]:
        df["log_age"] = np.log(df["age"])  # age >= 1 day, so log is safe
        df = df.drop(columns="age")
    return df


def _strategy(strategy: str | None) -> str:
    s = strategy or load_config()["split"]["strategy"]
    if s not in ("group", "random"):
        raise ValueError(f"split strategy must be 'group' or 'random', got {s!r}")
    return s


def split_train_test(df: pd.DataFrame, strategy: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    cfg = load_config()["split"]
    idx = np.arange(len(df))
    if _strategy(strategy) == "group":
        gss = GroupShuffleSplit(n_splits=1, test_size=cfg["test_size"], random_state=cfg["test_seed"])
        train_idx, test_idx = next(gss.split(idx, groups=df["mix_id"]))
    else:
        train_idx, test_idx = train_test_split(idx, test_size=cfg["test_size"], random_state=cfg["test_seed"])
    return np.sort(train_idx), np.sort(test_idx)


@dataclass(frozen=True)
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    groups_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    groups_test: np.ndarray
    feature_names: list[str]
    strategy: str


@lru_cache(maxsize=4)
def load_dataset(strategy: str | None = None) -> Dataset:
    """Cleaned train/test arrays, built from the raw file once per process."""
    strategy = _strategy(strategy)
    df = clean(load_raw())
    tr, te = split_train_test(df, strategy)
    feats = feature_columns()
    X, y, g = df[feats].to_numpy(float), df[TARGET].to_numpy(float), df["mix_id"].to_numpy()
    return Dataset(X[tr], y[tr], g[tr], X[te], y[te], g[te], feats, strategy)


def cv_splits(groups: np.ndarray, seed: int, strategy: str | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """k-fold CV indices into the training set. Same seed -> same folds for every search method."""
    k = load_config()["cv"]["n_splits"]
    dummy = np.zeros(len(groups))
    if _strategy(strategy) == "group":
        return list(GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(dummy, groups=groups))
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(dummy))


def summary() -> dict:
    raw = load_raw()
    df = clean(raw)
    data = load_dataset()
    folds = cv_splits(data.groups_train, seed=0)
    return {
        "raw_rows": len(raw),
        "exact_duplicates_dropped": len(raw) - len(df),
        "clean_rows": len(df),
        "distinct_mixes": int(df["mix_id"].nunique()),
        "split_strategy": data.strategy,
        "train_rows": len(data.y_train),
        "test_rows": len(data.y_test),
        "train_mixes": len(set(data.groups_train)),
        "test_mixes": len(set(data.groups_test)),
        "train_strength_mean_sd": [round(float(data.y_train.mean()), 2), round(float(data.y_train.std()), 2)],
        "test_strength_mean_sd": [round(float(data.y_test.mean()), 2), round(float(data.y_test.std()), 2)],
        "cv_folds": len(folds),
        "cv_val_fold_sizes_seed0": [len(v) for _, v in folds],
        "features": data.feature_names,
    }


def main() -> None:
    out = path(load_config()["dataset"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    tr, _ = split_train_test(df)
    df["split"] = np.where(np.isin(np.arange(len(df)), tr), "train", "test")
    df.to_csv(out / "concrete_clean.csv", index=False)
    s = summary()
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    for k, v in s.items():
        print(f"{k:28s} {v}")
    print(f"\nWrote {out / 'concrete_clean.csv'} and summary.json")


if __name__ == "__main__":
    main()
