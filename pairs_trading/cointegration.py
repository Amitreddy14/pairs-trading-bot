"""Do two prices share a long-run relationship, and how strong is the pull back to it?"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

SIGNIFICANCE = 0.05


@dataclass(frozen=True)
class PairTest:
    """Engle-Granger test of log(first) = alpha + beta * log(second) + spread."""

    p_value: float
    reverse_p_value: float  # the same test with the two stocks swapped
    beta: float
    correlation: float  # of daily returns
    half_life: float  # days for half of a gap to close; infinite if it does not close

    @property
    def cointegrated(self) -> bool:
        """Pass only if both orderings reject "no cointegration", so the order cannot matter."""
        return max(self.p_value, self.reverse_p_value) < SIGNIFICANCE


def check_pair(prices: pd.DataFrame) -> PairTest:
    """Test the first two columns over the whole period given."""
    logs = pd.DataFrame(np.log(prices.iloc[:, :2]))
    first, second = logs.iloc[:, 0], logs.iloc[:, 1]
    fit = sm.OLS(first, sm.add_constant(second)).fit()
    returns = logs.diff().dropna()
    return PairTest(
        p_value=float(coint(first, second)[1]),
        reverse_p_value=float(coint(second, first)[1]),
        beta=float(fit.params.iloc[1]),
        correlation=float(returns.iloc[:, 0].corr(returns.iloc[:, 1])),
        half_life=half_life(fit.resid),
    )


def half_life(spread: pd.Series) -> float:
    """Fit change = a + k * previous level. A gap then halves every ln(0.5) / ln(1 + k) days."""
    previous = spread.shift(1).dropna()
    change = spread.diff().dropna()
    k = float(sm.OLS(change, sm.add_constant(previous)).fit().params.iloc[1])
    if k >= 0:
        return float("inf")
    if k <= -1:
        return 0.0
    return float(np.log(0.5) / np.log(1 + k))
