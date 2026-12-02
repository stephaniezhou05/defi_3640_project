
import argparse
import time

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import t

from market import MarketConfig, SCENARIOS

from traders import TraderConfig

from fee_strategies import FeeConfig, STRATEGIES

from simulation import (
    SimulationConfig,
    compare_strategies,
)

from advanced_risk import (
    summarize_path,
    summarize_monte_carlo,
)


def run_one_experiment(job):

    (
        path_id,
        market_seed,
        trader_seed,
        scenario,
        liquidity_scale,
        fee_sensitivity,
        fee_config,
    ) = job

    market_config = MarketConfig(
        seed=market_seed
    )

    trader_config = TraderConfig(
        seed=trader_seed,
        fee_sensitivity=fee_sensitivity,
        base_fee=fee_config.base_fee
    )

    sim_config = SimulationConfig(
        liquidity_scale=liquidity_scale
    )

    states, trades = compare_strategies(
        scenario=scenario,
        market_config=market_config,
        trader_config=trader_config,
        fee_config=fee_config,
        sim_config=sim_config
    )

    records = []

    for strategy, group in states.groupby(
        "strategy", sort=False
    ):

        trade_subset = trades[
            trades["strategy"] == strategy
        ]

        summary = summarize_path(
            group,
            trade_subset,
            market_config.hours_per_step
        )

        summary.update({

            "path_id": path_id,

            "market_seed": market_seed,

            "trader_seed": trader_seed,

            "liquidity_scale": liquidity_scale,

            "fee_sensitivity": fee_sensitivity,
        })

        records.append(summary)

    return records


def paired_comparisons(results):

    grouping = [
        "scenario",
        "liquidity_scale",
        "fee_sensitivity",
    ]

    records = []

    for keys, group in results.groupby(
        grouping, sort=False
    ):

        fixed = group[
            group["strategy"] == "fixed"
        ]

        for strategy in STRATEGIES:

            if strategy == "fixed":
                continue

            adaptive = group[
                group["strategy"] == strategy
            ]

            paired = adaptive.merge(
                fixed,
                on=[
                    "path_id",
                    "market_seed",
                    "trader_seed",
                ],
                suffixes=("_adaptive", "_fixed"),
                validate="one_to_one"
            )

            if paired.empty:
                continue

            differences = (
                paired["relative_return_adaptive"]
                - paired["relative_return_fixed"]
            )

            n = len(differences)

            mean_difference = differences.mean()

            if n > 1:

                se = (
                    differences.std(ddof=1)
                    / np.sqrt(n)
                )

                critical_value = t.ppf(
                    0.975, df=n - 1
                )

                margin = critical_value * se

            else:

                se = np.nan

                margin = np.nan

            usd_improvement = (
                paired["lp_vs_hodl_usd_adaptive"]
                - paired["lp_vs_hodl_usd_fixed"]
            )

            fixed_volume = paired[
                "ordinary_volume_fixed"
            ].replace(0, np.nan)

            volume_retention = (
                paired["ordinary_volume_adaptive"]
                / fixed_volume
            )

            fixed_arb = paired[
                "arbitrage_profit_fixed"
            ].replace(0, np.nan)

            arb_reduction = (
                1
                - paired["arbitrage_profit_adaptive"]
                / fixed_arb
            )

            record = dict(
                zip(grouping, keys)
            )

            record.update({

                "strategy": strategy,

                "n_pairs": n,

                "mean_improvement":
                    mean_difference,

                "standard_error": se,

                "ci_lower":
                    mean_difference - margin,

                "ci_upper":
                    mean_difference + margin,

                "mean_improvement_usd":
                    usd_improvement.mean(),

                "probability_beat_fixed":
                    (differences > 1e-10).mean(),

                "probability_tie_fixed":
                    (
                        differences.abs() <= 1e-10
                    ).mean(),

                "mean_volume_retention":
                    volume_retention.mean(),

                "mean_arbitrage_reduction":
                    arb_reduction.mean(),
            })

            records.append(record)

    return pd.DataFrame(records)


def run_monte_carlo(
    n_paths=10,
    scenarios=SCENARIOS,
    liquidity_levels=(1.0,),
    fee_sensitivities=(100.0,),
    master_seed=2026,
    workers=1,
    output_dir="results/pilot",
    fee_config=FeeConfig(),
):

    if n_paths < 1:
        raise ValueError("At least one path required.")

    if workers < 1:
        raise ValueError("At least one worker required.")

    configurations = list(
        product(
            scenarios,
            liquidity_levels,
            fee_sensitivities
        )
    )

    # Independent seeds across simulation paths.
    # Shared seeds across competing strategies.

    seed_sequences = np.random.SeedSequence(
        master_seed
    ).spawn(n_paths)

    seeds = [
        tuple(
            int(x)
            for x in sequence.generate_state(2)
        )
        for sequence in seed_sequences
    ]

    jobs = []

    for scenario, depth, sensitivity in configurations:

        for path_id, seed_pair in enumerate(seeds):

            jobs.append((
                path_id,
                seed_pair[0],
                seed_pair[1],
                scenario,
                depth,
                sensitivity,
                fee_config
            ))

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_file = (
        output_dir / "path_results_partial.csv"
    )

    print("\n=== MONTE CARLO EXPERIMENT ===")

    print("Independent paths per configuration:", n_paths)

    print("Market configurations:", len(configurations))

    print("Strategy simulations:", len(jobs) * len(STRATEGIES))

    print("Workers:", workers)

    print("Master seed:", master_seed)

    records = []

    start_time = time.perf_counter()

    def collect(iterator):

        for index, batch in enumerate(
            iterator, start=1
        ):

            records.extend(batch)

            if index % 10 == 0 or index == len(jobs):

                elapsed = (
                    time.perf_counter() - start_time
                )

                print(
                    f"Completed {index:,}/{len(jobs):,} "
                    f"path groups | "
                    f"{elapsed:.1f}s elapsed",
                    flush=True
                )

            if index % 50 == 0:

                pd.DataFrame(records).to_csv(
                    checkpoint_file,
                    index=False
                )

    if workers == 1:

        collect(
            map(run_one_experiment, jobs)
        )

    else:

        with ProcessPoolExecutor(
            max_workers=workers
        ) as executor:

            collect(
                executor.map(
                    run_one_experiment,
                    jobs,
                    chunksize=1
                )
            )

    results = pd.DataFrame(records)

    risk_summary = summarize_monte_carlo(
        results
    )

    comparisons = paired_comparisons(
        results
    )

    results.to_csv(
        output_dir / "path_results.csv",
        index=False
    )

    risk_summary.to_csv(
        output_dir / "risk_summary.csv",
        index=False
    )

    comparisons.to_csv(
        output_dir / "paired_comparisons.csv",
        index=False
    )

    if checkpoint_file.exists():
        checkpoint_file.unlink()

    elapsed = time.perf_counter() - start_time

    print("\n=== EXPERIMENT COMPLETED ===")

    print(f"Total runtime: {elapsed:.2f} seconds")

    print(f"Strategy simulations: {len(results):,}")

    print(
        "Simulations per second:",
        round(len(results) / elapsed, 2)
    )

    columns = [
        "scenario",
        "strategy",
        "mean_improvement_usd",
        "mean_volume_retention",
        "probability_beat_fixed",
    ]

    print("\n=== PAIRED COMPARISONS ===\n")

    print(
        comparisons[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nResults saved to:", output_dir)

    return results, risk_summary, comparisons


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--paths", type=int, default=10
    )

    parser.add_argument(
        "--workers", type=int, default=1
    )

    parser.add_argument(
        "--seed", type=int, default=2026
    )

    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=list(SCENARIOS)
    )

    parser.add_argument(
        "--liquidity",
        nargs="+",
        type=float,
        default=[1.0]
    )

    parser.add_argument(
        "--sensitivity",
        nargs="+",
        type=float,
        default=[100.0]
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.30
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.015
    )

    parser.add_argument(
        "--output",
        default="results/pilot"
    )

    args = parser.parse_args()

    fee_config = replace(
        FeeConfig(),
        volatility_sensitivity=args.alpha,
        liquidity_sensitivity=args.beta
    )

    run_monte_carlo(
        n_paths=args.paths,
        scenarios=args.scenarios,
        liquidity_levels=args.liquidity,
        fee_sensitivities=args.sensitivity,
        master_seed=args.seed,
        workers=args.workers,
        output_dir=args.output,
        fee_config=fee_config
    )


if __name__ == "__main__":
    main()
