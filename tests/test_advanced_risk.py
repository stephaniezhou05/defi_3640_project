
import numpy as np
import pytest

from advanced_risk import (
    maximum_drawdown,
    value_at_risk,
    conditional_value_at_risk,
    annualized_volatility,
    weighted_average,
    summarize_path,
)

from simulation import run_simulation

from market import MarketConfig


def test_zero_drawdown():

    assert maximum_drawdown(
        [100, 110, 120]
    ) == 0


def test_known_drawdown():

    assert np.isclose(
        maximum_drawdown(
            [100, 120, 90, 110]
        ),
        0.25
    )


def test_drawdown_recovery():

    assert np.isclose(
        maximum_drawdown(
            [100, 80, 120]
        ),
        0.20
    )


def test_known_var():

    losses = np.arange(1, 101)

    assert np.isclose(
        value_at_risk(losses),
        95.05
    )


def test_known_cvar():

    losses = np.arange(1, 101)

    assert np.isclose(
        conditional_value_at_risk(losses),
        98.0
    )


def test_fractional_tail():

    assert np.isclose(
        conditional_value_at_risk(
            [1, 2, 3, 4],
            confidence=0.60
        ),
        3.625
    )


def test_constant_loss():

    assert np.isclose(
        conditional_value_at_risk(
            [5] * 100
        ),
        5.0
    )


def test_negative_losses():

    losses = [-0.1] * 100

    assert np.isclose(
        conditional_value_at_risk(losses),
        -0.1
    )


def test_cvar_above_var():

    losses = np.arange(1, 101)

    assert (
        conditional_value_at_risk(losses)
        >= value_at_risk(losses)
    )


def test_zero_volatility():

    assert annualized_volatility(
        [100] * 10
    ) == 0


def test_weighted_average():

    assert np.isclose(
        weighted_average(
            [1, 3],
            [1, 3]
        ),
        2.5
    )


def test_invalid_confidence():

    with pytest.raises(ValueError):

        value_at_risk(
            [1, 2, 3],
            confidence=1
        )


def test_path_summary():

    states, trades = run_simulation(
        market_config=MarketConfig(
            n_steps=24,
            shock_step=12
        )
    )

    summary = summarize_path(
        states, trades
    )

    assert np.isclose(
        summary["lp_loss"],
        -summary["lp_return"]
    )

    assert np.isclose(
        summary["final_lp_value"],
        states["lp_value"].iloc[-1]
    )

    assert (
        0 <= summary["max_drawdown"] < 1
    )

    assert np.isclose(
        summary["total_volume"],
        summary["ordinary_volume"]
        + summary["arbitrage_volume"]
    )
