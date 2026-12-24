"""Turn the spread into a z-score, and the z-score into positions."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS


def rolling_zscore(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Columns `beta` and `z` for each day, using only that day and the ones before it.

    Each day refits log(first) = alpha + beta * log(second) on the last `window` days. The spread
    is that day's residual, and z is the spread divided by the residuals' standard deviation.
    """
    logs = pd.DataFrame(np.log(prices.iloc[:, :2]))
    first, second = logs.iloc[:, 0], logs.iloc[:, 1]
    fit = RollingOLS(first, sm.add_constant(second), window=window).fit()
    alpha, beta = fit.params.iloc[:, 0], fit.params.iloc[:, 1]
    spread = first - alpha - beta * second
    return pd.DataFrame({"beta": beta, "z": spread / np.sqrt(fit.mse_resid)})


def target_positions(
    signals: pd.DataFrame,
    entry: float = 2.0,
    exit_level: float = 0.0,
    max_leg_ratio: float = 2.0,
    allow_entry: Callable[[int], bool] | None = None,
) -> pd.Series:
    """The position wanted at each close: +1 long the spread, -1 short it, 0 flat.

    Long the spread means long the first stock and short the second. Enter beyond +/- `entry`,
    leave once z has come back to `exit_level` from that side.

    Skip an entry if one leg would be more than `max_leg_ratio` times the other. A hedge ratio near
    zero is really a bet on one stock, and a negative one would buy both. `allow_entry(row)` can
    veto an entry too.
    """
    if not 0 <= exit_level < entry:
        raise ValueError("The exit level must be at least 0 and below the entry level.")
    if max_leg_ratio < 1:
        raise ValueError("The largest leg ratio must be at least 1.")
    position = 0
    path = []
    for row, (beta, z) in enumerate(zip(signals["beta"], signals["z"], strict=True)):
        if position != 0 and position * z >= -exit_level:
            position = 0
        if (
            position == 0
            and abs(z) > entry
            and beta > 0
            and max(beta, 1 / beta) <= max_leg_ratio
            and (allow_entry is None or allow_entry(row))
        ):
            position = -1 if z > 0 else 1
        path.append(position)
    return pd.Series(path, index=signals.index, name="position")
