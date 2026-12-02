
import numpy as np
import pytest

from fee_strategies import (
    FeeConfig,
    STRATEGIES,
    realized_volatility,
    liquidity_depletion,
    calculate_fee,
)


def get_fee(strategy, **kwargs):

    inputs = {
        "strategy": strategy,
        "config": FeeConfig(),
        "market_price": 3000,
        "initial_price": 3000,
        "log_returns": [0.001] * 24,
        "current_liquidity": 100,
        "reference_liquidity": 100,
    }

    inputs.update(kwargs)

    return calculate_fee(**inputs)


def test_fixed_fee():

    assert get_fee("fixed") == 0.003


def test_empty_volatility():

    assert realized_volatility([]) == 0


def test_known_volatility():

    assert np.isclose(
        realized_volatility([0.02, -0.02]),
        0.02
    )


def test_rolling_window():

    returns = [0.5, 0.01, -0.01]

    assert np.isclose(
        realized_volatility(returns, window=2),
        0.01
    )


def test_liquidity_depletion():

    assert np.isclose(
        liquidity_depletion(50, 100),
        0.5
    )


def test_no_liquidity_depletion():

    assert liquidity_depletion(120, 100) == 0


def test_volatility_response():

    low = get_fee(
        "volatility",
        log_returns=[0.001] * 24
    )

    high = get_fee(
        "volatility",
        log_returns=[0.02] * 24
    )

    assert high > low


def test_liquidity_response():

    normal = get_fee("liquidity")

    stressed = get_fee(
        "liquidity",
        current_liquidity=50
    )

    assert stressed > normal


def test_displacement_response():

    assert get_fee(
        "displacement",
        market_price=2400
    ) > get_fee("displacement")


def test_hybrid_response():

    inputs = {
        "log_returns": [0.01] * 24,
        "current_liquidity": 80,
    }

    hybrid = get_fee("hybrid", **inputs)

    assert hybrid >= get_fee(
        "volatility", **inputs
    )

    assert hybrid >= get_fee(
        "liquidity", **inputs
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_fee_bounds(strategy):

    fee = get_fee(
        strategy,
        market_price=1000,
        log_returns=[1.0] * 24,
        current_liquidity=1
    )

    assert 0.003 <= fee <= 0.01
