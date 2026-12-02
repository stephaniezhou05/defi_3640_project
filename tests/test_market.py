
import numpy as np
import pytest

from market import (
    MarketConfig,
    generate_market_path,
    SCENARIOS,
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_positive_prices(scenario):

    config = MarketConfig()

    path = generate_market_path(config, scenario)

    assert (path["market_price"] > 0).all()


def test_path_length():

    config = MarketConfig(n_steps=168)

    path = generate_market_path(config)

    assert len(path) == 169


def test_initial_price():

    config = MarketConfig(initial_price=3000)

    path = generate_market_path(config)

    assert path["market_price"].iloc[0] == 3000


def test_reproducibility():

    config = MarketConfig(seed=42)

    p1 = generate_market_path(config)
    p2 = generate_market_path(config)

    assert np.allclose(
        p1["market_price"],
        p2["market_price"]
    )


def test_flash_crash():

    config = MarketConfig(
        annual_volatility=0,
        annual_drift=0,
        shock_step=72,
        shock_size=-0.30
    )

    path = generate_market_path(
        config,
        "flash_crash"
    )

    assert np.isclose(
        path["market_price"].iloc[72],
        2100
    )


def test_zero_volatility():

    config = MarketConfig(
        annual_volatility=0,
        annual_drift=0
    )

    path = generate_market_path(config)

    assert np.allclose(
        path["market_price"],
        3000
    )
