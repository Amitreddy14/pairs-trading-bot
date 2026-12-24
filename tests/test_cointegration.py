import numpy as np
import pandas as pd
import pytest

from pairs_trading.cointegration import check_pair, half_life


def test_finds_the_relationship_built_into_the_demo_pair(demo):
    test = check_pair(demo)
    assert test.cointegrated
    assert test.beta == pytest.approx(0.9, abs=0.05)
    assert test.half_life == pytest.approx(10, abs=3)


def test_rejects_most_unrelated_random_walks():
    """With no real link, about 5% should pass by luck, not many more."""
    rng = np.random.default_rng(0)
    passed = 0
    for _ in range(60):
        walks = np.exp(np.cumsum(rng.normal(0, 0.01, (300, 2)), axis=0))
        passed += check_pair(pd.DataFrame(walks, columns=["A", "B"])).cointegrated
    assert passed <= 8


def test_correlation_is_not_cointegration():
    """Same daily moves plus separate drifts: highly correlated, but the gap never closes."""
    rng = np.random.default_rng(1)
    shared = rng.normal(0, 0.01, 1000)
    a = np.cumsum(shared + rng.normal(0, 0.004, 1000))
    b = np.cumsum(shared + rng.normal(0, 0.004, 1000))
    test = check_pair(pd.DataFrame({"A": np.exp(a), "B": np.exp(b)}))
    assert test.correlation > 0.8
    assert not test.cointegrated


def test_half_life_edge_cases():
    halving = pd.Series(0.5 ** np.arange(20))
    assert half_life(halving) == pytest.approx(1)
    assert half_life(1 / halving) == float("inf")
    assert half_life(pd.Series([1.0, -1.1, 1.2, -1.3, 1.4, -1.5])) == 0
