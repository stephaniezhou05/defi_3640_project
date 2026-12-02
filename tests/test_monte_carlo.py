
import numpy as np
import pandas as pd

from fee_strategies import STRATEGIES

from monte_carlo import (
    paired_comparisons,
    run_one_experiment,
)

from fee_strategies import FeeConfig


def synthetic_results():

    records = []

    for i in range(10):

        for strategy in STRATEGIES:

            improvement = (
                0 if strategy == "fixed"
                else 0.01
            )

            records.append({

                "scenario": "normal",

                "liquidity_scale": 1.0,

                "fee_sensitivity": 100.0,

                "strategy": strategy,

                "path_id": i,

                "market_seed": i,

                "trader_seed": i + 100,

                "relative_return":
                    i * 0.001 + improvement,

                "lp_vs_hodl_usd":
                    improvement * 600000,

                "ordinary_volume":
                    1000 if strategy == "fixed"
                    else 800,

                "arbitrage_profit":
                    100 if strategy == "fixed"
                    else 60,
            })

    return pd.DataFrame(records)


def test_paired_improvement():

    results = paired_comparisons(
        synthetic_results()
    )

    assert np.allclose(
        results["mean_improvement"],
        0.01
    )


def test_volume_retention():

    results = paired_comparisons(
        synthetic_results()
    )

    assert np.allclose(
        results["mean_volume_retention"],
        0.80
    )


def test_arbitrage_reduction():

    results = paired_comparisons(
        synthetic_results()
    )

    assert np.allclose(
        results["mean_arbitrage_reduction"],
        0.40
    )


def test_win_probability():

    results = paired_comparisons(
        synthetic_results()
    )

    assert (
        results["probability_beat_fixed"] == 1
    ).all()


def test_constant_difference_ci():

    results = paired_comparisons(
        synthetic_results()
    )

    assert np.allclose(
        results["ci_lower"],
        results["ci_upper"]
    )


def test_experiment_output():

    job = (
        0,
        42,
        43,
        "normal",
        1.0,
        100.0,
        FeeConfig()
    )

    records = run_one_experiment(job)

    assert len(records) == 5

    assert {
        row["strategy"]
        for row in records
    } == set(STRATEGIES)

    assert all(
        row["path_id"] == 0
        for row in records
    )
