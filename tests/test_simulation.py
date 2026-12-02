
import numpy as np
import pandas as pd

from market import MarketConfig

from traders import TraderConfig

from fee_strategies import STRATEGIES, FeeConfig

from simulation import (
    SimulationConfig,
    run_simulation,
    compare_strategies,
)


def small_market(**kwargs):

    inputs = {
        "n_steps": 24,
        "shock_step": 12,
        "seed": 42,
    }

    inputs.update(kwargs)

    return MarketConfig(**inputs)


def test_simulation_length():

    states, _ = run_simulation(
        market_config=small_market()
    )

    assert len(states) == 25


def test_initial_portfolio_value():

    states, _ = run_simulation(
        market_config=small_market()
    )

    assert states["lp_value"].iloc[0] == 600000

    assert states["hodl_value"].iloc[0] == 600000


def test_positive_reserves():

    states, _ = run_simulation(
        market_config=small_market(),
        scenario="flash_crash"
    )

    assert (states["eth_reserve"] > 0).all()

    assert (states["usdc_reserve"] > 0).all()


def test_nondecreasing_invariant():

    states, _ = run_simulation(
        market_config=small_market()
    )

    assert (
        states["k"].diff().dropna() >= -1e-6
    ).all()


def test_cumulative_fees():

    states, _ = run_simulation(
        market_config=small_market()
    )

    assert (
        states["cumulative_fee_revenue"]
        .diff().dropna() >= 0
    ).all()

    assert np.isclose(
        states["step_fee_revenue"].sum(),
        states["cumulative_fee_revenue"].iloc[-1]
    )


def test_no_activity():

    states, _ = run_simulation(
        market_config=small_market(
            annual_volatility=0,
            annual_drift=0
        ),
        trader_config=TraderConfig(
            arrival_rate=0
        )
    )

    assert np.allclose(
        states["lp_value"], 600000
    )

    assert np.allclose(
        states["lp_vs_hodl_usd"], 0
    )

    assert np.allclose(
        states["cumulative_fee_revenue"], 0
    )


def test_identical_market_paths():

    states, _ = compare_strategies(
        market_config=small_market()
    )

    reference = states[
        states["strategy"] == "fixed"
    ]["market_price"].to_numpy()

    for strategy in STRATEGIES:

        prices = states[
            states["strategy"] == strategy
        ]["market_price"].to_numpy()

        assert np.array_equal(prices, reference)


def test_identical_potential_order_counts():

    states, _ = compare_strategies(
        market_config=small_market()
    )

    counts = states.groupby(
        "strategy"
    )["potential_trades"].sum()

    assert counts.nunique() == 1


def test_simulation_reproducibility():

    a, _ = run_simulation(
        market_config=small_market()
    )

    b, _ = run_simulation(
        market_config=small_market()
    )

    pd.testing.assert_frame_equal(a, b)


def test_arbitrage_profit_accounting():

    _, trades = run_simulation(
        market_config=small_market(),
        scenario="flash_crash"
    )

    arb = trades[
        trades["agent"] == "arbitrage"
    ]

    assert (
        arb["arbitrage_profit_usd"] >= -1e-6
    ).all()

    assert np.allclose(
        arb["arbitrage_profit_usd"],
        -arb["pool_value_change_usd"],
        atol=1e-6
    )


def test_final_price_within_fee_band():

    states, _ = run_simulation(
        strategy="hybrid",
        market_config=small_market(),
        scenario="flash_crash"
    )

    lower = (
        states["amm_price"]
        * (1 - states["fee"])
    )

    upper = (
        states["amm_price"]
        / (1 - states["fee"])
    )

    assert (
        states["market_price"] >= lower - 1e-6
    ).all()

    assert (
        states["market_price"] <= upper + 1e-6
    ).all()


def test_liquidity_stress():

    states, _ = run_simulation(
        strategy="liquidity",
        market_config=small_market(),
        sim_config=SimulationConfig(
            liquidity_scale=0.5
        )
    )

    assert states["lp_value"].iloc[0] == 300000

    assert states["fee"].iloc[1] > 0.003


def test_equal_fee_strategies():

    states, _ = compare_strategies(
        market_config=small_market(),
        fee_config=FeeConfig(
            volatility_sensitivity=0,
            liquidity_sensitivity=0,
            displacement_sensitivity=0
        )
    )

    final_values = states.groupby(
        "strategy"
    )["lp_value"].last()

    assert np.allclose(
        final_values,
        final_values.iloc[0]
    )
