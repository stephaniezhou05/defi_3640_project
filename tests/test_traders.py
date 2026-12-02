
import numpy as np
import pandas as pd
import pytest

from amm import ConstantProductAMM

from traders import (
    TraderConfig,
    participation_probability,
    generate_potential_orders,
    execute_ordinary_order,
)


def make_order(direction="buy", threshold=0.0):

    return {
        "order_id": 0,
        "step": 1,
        "direction": direction,
        "notional_usd": 1000.0,
        "decision_threshold": threshold,
    }


def test_base_fee_participation():

    config = TraderConfig()

    assert participation_probability(
        config.base_fee, config
    ) == 1.0


def test_fee_sensitive_participation():

    config = TraderConfig()

    probabilities = [
        participation_probability(fee, config)
        for fee in [0.003, 0.005, 0.007, 0.01]
    ]

    assert all(
        a >= b
        for a, b in zip(
            probabilities, probabilities[1:]
        )
    )


def test_insensitive_traders():

    config = TraderConfig(
        fee_sensitivity=0
    )

    assert participation_probability(
        0.01, config
    ) == 1.0


def test_order_reproducibility():

    config = TraderConfig(seed=42)

    a = generate_potential_orders(168, config)
    b = generate_potential_orders(168, config)

    pd.testing.assert_frame_equal(a, b)


def test_valid_order_sizes():

    config = TraderConfig()

    orders = generate_potential_orders(
        168, config
    )

    assert (orders["notional_usd"] > 0).all()

    assert (
        orders["notional_usd"]
        <= config.max_trade_usd
    ).all()


def test_zero_arrivals():

    config = TraderConfig(arrival_rate=0)

    orders = generate_potential_orders(
        168, config
    )

    assert orders.empty


@pytest.mark.parametrize(
    "direction", ["buy", "sell"]
)
def test_trade_execution(direction):

    amm = ConstantProductAMM()

    result = execute_ordinary_order(
        amm,
        make_order(direction),
        3000,
        TraderConfig()
    )

    assert result["executed"]

    assert result["volume_usd"] == 1000

    assert np.isclose(
        result["fee_revenue_usd"], 3.0
    )

    assert amm.eth > 0
    assert amm.usdc > 0

    assert result["k_after"] >= result["k_before"]

    assert result["slippage"] > 0


def test_buy_increases_price():

    amm = ConstantProductAMM()

    initial_price = amm.price

    execute_ordinary_order(
        amm,
        make_order("buy"),
        3000,
        TraderConfig()
    )

    assert amm.price > initial_price


def test_sell_decreases_price():

    amm = ConstantProductAMM()

    initial_price = amm.price

    execute_ordinary_order(
        amm,
        make_order("sell"),
        3000,
        TraderConfig()
    )

    assert amm.price < initial_price


def test_rejected_trade():

    amm = ConstantProductAMM(fee=0.01)

    initial_eth = amm.eth
    initial_usdc = amm.usdc

    result = execute_ordinary_order(
        amm,
        make_order(threshold=0.99),
        3000,
        TraderConfig()
    )

    assert not result["executed"]

    assert result["volume_usd"] == 0

    assert result["fee_revenue_usd"] == 0

    assert amm.eth == initial_eth
    assert amm.usdc == initial_usdc


def test_common_random_numbers():

    config = TraderConfig()

    orders = generate_potential_orders(
        168, config
    )

    low_fee_orders = (
        orders["decision_threshold"]
        < participation_probability(0.003, config)
    )

    high_fee_orders = (
        orders["decision_threshold"]
        < participation_probability(0.01, config)
    )

    assert (
        ~high_fee_orders | low_fee_orders
    ).all()

    assert high_fee_orders.sum() < low_fee_orders.sum()
