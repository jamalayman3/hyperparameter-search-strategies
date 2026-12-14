"""Guarantees of the data protocol: cleaning, leakage-free splits, seed-driven folds."""
import numpy as np

from ciohpo.data import MIX_COLUMNS, clean, cv_splits, load_dataset, load_raw


def test_raw_file_matches_uci_description():
    df = load_raw()
    assert df.shape == (1030, 9)
    assert not df.isna().any().any()


def test_clean_drops_exact_duplicates_only():
    df = clean(load_raw())
    assert len(df) == 1005
    assert df["mix_id"].nunique() == 428


def test_test_set_shares_no_mix_with_training():
    data = load_dataset("group")
    assert not set(data.groups_train) & set(data.groups_test)
    assert len(data.y_train) + len(data.y_test) == 1005


def test_cv_folds_are_group_disjoint_and_cover_training_set():
    data = load_dataset("group")
    folds = cv_splits(data.groups_train, seed=0, strategy="group")
    for tr, va in folds:
        assert not set(data.groups_train[tr]) & set(data.groups_train[va])
    all_val = np.sort(np.concatenate([va for _, va in folds]))
    assert np.array_equal(all_val, np.arange(len(data.y_train)))


def test_same_seed_same_folds_different_seed_different_folds():
    g = load_dataset("group").groups_train
    a, b, c = cv_splits(g, 7), cv_splits(g, 7), cv_splits(g, 8)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert any(not np.array_equal(x[1], y[1]) for x, y in zip(a, c))


def test_log_age_feature_present():
    data = load_dataset()
    assert data.feature_names[-1] == "log_age"
    assert data.feature_names[:7] == MIX_COLUMNS
