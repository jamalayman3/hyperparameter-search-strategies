"""The statistics building blocks agree with reference implementations and known values."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats as st
from statsmodels.stats.multitest import multipletests

from ciohpo.stats import friedman, holm, kendall_w, kendall_w_exact_p, rank_biserial


def test_holm_matches_statsmodels():
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.2, 0.0001])
    assert np.allclose(holm(p), multipletests(p, method="holm")[1])


def test_rank_biserial_extremes_and_sign():
    a, b = np.arange(10.0), np.arange(10.0) + 1          # a lower on every pair
    assert rank_biserial(a, b) == -1.0
    assert rank_biserial(b, a) == 1.0
    assert rank_biserial(a, a) == 0.0


def test_rank_biserial_matches_wilcoxon_statistic():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20), rng.normal(size=20)
    d = a - b
    r = st.rankdata(np.abs(d))
    t_plus, total = r[d > 0].sum(), r.sum()
    assert rank_biserial(a, b) == pytest.approx((2 * t_plus - total) / total)


def test_friedman_kendall_w_is_one_when_every_block_agrees():
    wide = pd.DataFrame({"x": np.arange(8.0), "y": np.arange(8.0) + 10, "z": np.arange(8.0) + 20})
    f = friedman(wide)
    assert f["kendall_w"] == pytest.approx(1.0)
    assert f["mean_ranks"] == {"x": 1.0, "y": 2.0, "z": 3.0}


def test_kendall_w_range_and_exact_p():
    agree = np.array([[1, 2, 3, 4, 5]] * 3)
    assert kendall_w(agree) == pytest.approx(1.0)
    # Row 1 fixed, rows 2-3 permuted: only 1 of the 120 x 120 layouts reaches W = 1
    assert kendall_w_exact_p(agree) == pytest.approx(1 / 120 ** 2)
    opposed = np.array([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [3, 3, 3, 3, 3]])
    assert 0 <= kendall_w(opposed) < 0.2
