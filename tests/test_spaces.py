"""Search-space decoding and the budget fairness rule."""
import numpy as np
import pytest

from ciohpo.models import MODELS
from ciohpo.spaces import Param, get_budget, get_space


def test_int_decoding_gives_each_integer_an_equal_share():
    p = Param("k", "int", 1, 4)
    assert [p.decode(u) for u in (0, 0.24, 0.26, 0.49, 0.51, 0.74, 0.76, 1.0)] == [1, 1, 2, 2, 3, 3, 4, 4]


def test_log_float_midpoint_is_geometric_mean():
    p = Param("C", "float", 0.01, 100, log=True)
    assert p.decode(0.5) == pytest.approx(1.0)
    assert p.decode(0.0) == pytest.approx(0.01) and p.decode(1.0) == pytest.approx(100)


def test_categorical_decoding_splits_cube_evenly():
    p = Param("kernel", "cat", choices=("rbf", "poly"))
    assert [p.decode(u) for u in (0, 0.49, 0.5, 1.0)] == ["rbf", "rbf", "poly", "poly"]


def test_out_of_range_input_is_clipped():
    p = Param("x", "float", 2, 4)
    assert p.decode(-1) == 2 and p.decode(5) == 4


@pytest.mark.parametrize("model", MODELS)
def test_random_points_decode_inside_bounds_with_right_types(model):
    space = get_space(model)
    for u in space.sample(np.random.default_rng(0), 500):
        params = space.decode(u)
        for p in space.params:
            v = params[p.name]
            if p.kind == "cat":
                assert v in p.choices
            else:
                assert p.low <= v <= p.high
                assert isinstance(v, int) if p.kind == "int" else isinstance(v, float)


@pytest.mark.parametrize("model", MODELS)
def test_grid_size_equals_budget_equals_population_times_generations(model):
    b = get_budget(model)
    assert len(get_space(model).grid(b.grid_levels)) == b.evaluations == b.population * b.generations


@pytest.mark.parametrize("model", MODELS)
def test_grid_points_are_all_distinct_settings(model):
    space, b = get_space(model), get_budget(model)
    decoded = {tuple(space.decode(u).values()) for u in space.grid(b.grid_levels)}
    assert len(decoded) == b.evaluations


@pytest.mark.parametrize("model", MODELS)
def test_budget_rule_population_is_three_per_dimension(model):
    b, d = get_budget(model), get_space(model).dim
    assert b.population == 3 * d and b.generations == 12 and b.evaluations == 36 * d
