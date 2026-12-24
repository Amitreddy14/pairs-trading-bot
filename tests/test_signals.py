import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pairs_trading.signals import rolling_zscore, target_positions


def positions(z: list[float], beta: float | list[float] = 1.0, **kwargs) -> list[int]:
    return target_positions(pd.DataFrame({"beta": beta, "z": z}), **kwargs).tolist()


def test_zscore_matches_a_plain_regression(demo):
    window, day = 100, 400
    logs = np.log(demo.iloc[day - window + 1 : day + 1, :2])
    fit = sm.OLS(logs.iloc[:, 0], sm.add_constant(logs.iloc[:, 1])).fit()
    row = rolling_zscore(demo, window).iloc[day]
    assert row["beta"] == pytest.approx(fit.params.iloc[1])
    assert row["z"] == pytest.approx(fit.resid.iloc[-1] / np.sqrt(fit.mse_resid))


def test_zscore_never_looks_ahead(demo):
    changed = demo.copy()
    changed.iloc[501:] *= 3
    before, after = rolling_zscore(demo, 60), rolling_zscore(changed, 60)
    pd.testing.assert_frame_equal(before.iloc[:501], after.iloc[:501])


def test_enters_beyond_two_and_exits_at_zero():
    assert positions([0, 2.0, 2.1, 1.0, 0.1, 0.0, -1.9]) == [0, 0, -1, -1, -1, 0, 0]
    assert positions([0, -2.0, -2.1, -3.0, -0.1, 0.2, 1.9]) == [0, 0, 1, 1, 1, 0, 0]


def test_reverses_when_z_jumps_across_both_levels():
    assert positions([2.5, -2.5, 0.5]) == [-1, 1, 0]


def test_a_missing_zscore_means_flat():
    assert positions([np.nan, np.nan, 3.0]) == [0, 0, -1]


def test_skips_lopsided_and_negative_hedges():
    assert positions([3.0] * 5, beta=[0.49, 2.01, -1.0, 0.0, 0.5]) == [0, 0, 0, 0, -1]


def test_a_veto_blocks_entries_but_not_exits():
    asked = []

    def allow(row: int) -> bool:
        asked.append(row)
        return row == 1

    assert positions([3.0, 3.0, 1.0, -0.1], allow_entry=allow) == [0, -1, -1, 0]
    assert asked == [0, 1]


@pytest.mark.parametrize("bad", [{"exit_level": 2.0}, {"exit_level": -1}, {"max_leg_ratio": 0.5}])
def test_contradictory_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        positions([0.0], **bad)
