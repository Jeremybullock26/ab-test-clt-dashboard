import numpy as np
import pytest

from src import clt


@pytest.fixture
def exp_pop():
    return np.random.default_rng(0).exponential(scale=2.0, size=20_000)


def test_sample_means_match_theory(exp_pop):
    n, reps = 50, 20_000
    sm = clt.draw_sample_means(exp_pop, n, reps, seed=1)
    se = exp_pop.std() / np.sqrt(n)
    assert sm.means.shape == (reps,)
    assert abs(sm.means.mean() - exp_pop.mean()) < 4 * se / np.sqrt(reps)
    assert sm.means.std() == pytest.approx(se, rel=0.03)


def test_chunking_gives_same_result_as_one_shot(exp_pop, monkeypatch):
    a = clt.draw_sample_means(exp_pop, 100, 500, seed=7)
    monkeypatch.setattr(clt, "CHUNK_ELEMS", 1_000)  # force many chunks
    b = clt.draw_sample_means(exp_pop, 100, 500, seed=7)
    np.testing.assert_allclose(a.means, b.means)


def test_skew_of_means_shrinks_like_root_n(exp_pop):
    # Theory: skew(mean of n) = skew(population) / sqrt(n); exponential skew = 2
    sm = clt.draw_sample_means(exp_pop, 25, 40_000, seed=2)
    assert clt.skewness(sm.means) == pytest.approx(2 / 5, abs=0.06)


def test_ci_coverage_near_nominal_for_well_behaved_data():
    pop = np.random.default_rng(3).normal(10, 2, size=10_000)
    sm = clt.draw_sample_means(pop, 30, 5_000, seed=4)
    assert clt.ci_coverage(sm, pop.mean()) == pytest.approx(0.95, abs=0.015)


def test_cap_only_affects_non_binary():
    import pandas as pd

    df = pd.DataFrame({"revenue": np.arange(1, 101, dtype=float), "is_repeat": [0, 1] * 50,
                       "n_orders": np.arange(1, 101)})
    assert clt.population(df, "revenue", 90).max() == pytest.approx(np.percentile(df.revenue, 90))
    np.testing.assert_array_equal(clt.population(df, "is_repeat", 90), df.is_repeat)


def test_required_n_rule():
    assert clt.required_n(1.0) == 355
    assert clt.required_n(0.0) == 0
