
import argparse

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from market import MarketConfig, generate_market_path

from traders import (
    TraderConfig,
    generate_potential_orders,
)

from fee_strategies import FeeConfig

from simulation import (
    SimulationConfig,
    run_simulation,
)

from advanced_risk import (
    summarize_path,
    conditional_value_at_risk,
)


ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.5)

BETAS = (0.0, 0.005, 0.01, 0.015)

SCENARIOS = (
    "normal",
    "high_volatility",
    "flash_crash",
)

DEPTHS = (1.0, 0.5)


def build_experimental_paths(
    n_paths,
    master_seed
):

    seed_sequences = np.random.SeedSequence(
        master_seed
    ).spawn(n_paths)

    experiments = []

    for path_id, sequence in enumerate(
        seed_sequences
    ):

        market_seed, trader_seed = [
            int(x)
            for x in sequence.generate_state(2)
        ]

        market_config = MarketConfig(
            seed=market_seed
        )

        trader_config = TraderConfig(
            seed=trader_seed
        )

        orders = generate_potential_orders(
            market_config.n_steps,
            trader_config,
            market_config.hours_per_step
        )

        for scenario in SCENARIOS:

            market_path = generate_market_path(
                market_config,
                scenario
            )

            for depth in DEPTHS:

                experiments.append({
                    "path_id": path_id,
                    "scenario": scenario,
                    "depth": depth,
                    "market_config": market_config,
                    "trader_config": trader_config,
                    "market_path": market_path,
                    "potential_orders": orders,
                })

    return experiments


def evaluate_strategy(
    experiment,
    strategy,
    fee_config
):

    states, trades = run_simulation(
        strategy=strategy,
        scenario=experiment["scenario"],
        market_config=experiment["market_config"],
        trader_config=experiment["trader_config"],
        sim_config=SimulationConfig(
            liquidity_scale=experiment["depth"]
        ),
        fee_config=fee_config,
        market_path=experiment["market_path"],
        potential_orders=experiment["potential_orders"],
    )

    summary = summarize_path(
        states, trades
    )

    summary.update({
        "path_id": experiment["path_id"],
        "liquidity_scale": experiment["depth"],
    })

    return summary


def evaluate_candidate(
    experiments,
    baselines,
    alpha,
    beta,
    risk_aversion=0.5,
    min_volume_retention=0.80,
    max_tracking_error=0.006,
):

    fee_config = replace(
        FeeConfig(),
        volatility_sensitivity=alpha,
        liquidity_sensitivity=beta,
    )

    records = []

    for experiment, baseline in zip(
        experiments, baselines
    ):

        summary = evaluate_strategy(
            experiment,
            "hybrid",
            fee_config
        )

        fixed_volume = baseline["ordinary_volume"]

        summary["volume_retention"] = (
            summary["ordinary_volume"] / fixed_volume
            if fixed_volume > 0 else np.nan
        )

        summary["improvement"] = (
            summary["relative_return"]
            - baseline["relative_return"]
        )

        records.append(summary)

    results = pd.DataFrame(records)

    mean_return = results["relative_return"].mean()

    expected_shortfall = conditional_value_at_risk(
        results["relative_loss"]
    )

    volume_retention = results[
        "volume_retention"
    ].mean()

    tracking_error = results[
        "tracking_rmse"
    ].mean()

    objective = (
        mean_return
        - risk_aversion * expected_shortfall
    )

    feasible = (
        volume_retention >= min_volume_retention
        and tracking_error <= max_tracking_error
    )

    aggregate = {
        "alpha": alpha,
        "beta": beta,
        "mean_relative_return": mean_return,
        "relative_cvar_95": expected_shortfall,
        "mean_improvement": results["improvement"].mean(),
        "volume_retention": volume_retention,
        "tracking_rmse": tracking_error,
        "objective": objective,
        "feasible": feasible,
        "n_experiments": len(results),
    }

    return aggregate, results


def run_optimization(
    n_paths=5,
    master_seed=3001,
    output_dir="results/optimization",
    risk_aversion=0.5,
    min_volume_retention=0.80,
    max_tracking_error=0.006,
):

    if n_paths < 1:
        raise ValueError("n_paths must be positive.")

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    experiments = build_experimental_paths(
        n_paths,
        master_seed
    )

    print("Calibration environments:", len(experiments))

    print("Generating fixed-fee baselines...")

    baselines = [
        evaluate_strategy(
            experiment,
            "fixed",
            FeeConfig()
        )
        for experiment in experiments
    ]

    candidates = list(
        product(ALPHAS, BETAS)
    )

    records = []

    for index, (alpha, beta) in enumerate(
        candidates, start=1
    ):

        aggregate, _ = evaluate_candidate(
            experiments,
            baselines,
            alpha,
            beta,
            risk_aversion,
            min_volume_retention,
            max_tracking_error,
        )

        records.append(aggregate)

        print(
            f"[{index}/{len(candidates)}] "
            f"alpha={alpha:.3f} | "
            f"beta={beta:.3f} | "
            f"Return={aggregate['mean_relative_return']:.3%} | "
            f"Volume={aggregate['volume_retention']:.2%} | "
            f"Feasible={aggregate['feasible']}",
            flush=True
        )

    grid = pd.DataFrame(records)

    grid = grid.sort_values(
        "objective",
        ascending=False
    )

    grid.to_csv(
        output_dir / "optimization_grid.csv",
        index=False
    )

    feasible = grid[grid["feasible"]]

    if feasible.empty:

        print("\nNo feasible candidate found.")

        return grid, None

    best = feasible.iloc[0]

    best.to_frame().T.to_csv(
        output_dir / "selected_parameters.csv",
        index=False
    )

    print("\n=== SELECTED PARAMETERS ===")

    print(best.to_string())

    return grid, best


def evaluate_out_of_sample(
    selected,
    n_paths=50,
    master_seed=9001,
    output_dir="results/optimization",
):

    experiments = build_experimental_paths(
        n_paths,
        master_seed
    )

    baselines = [
        evaluate_strategy(
            experiment,
            "fixed",
            FeeConfig()
        )
        for experiment in experiments
    ]

    aggregate, results = evaluate_candidate(
        experiments,
        baselines,
        alpha=float(selected["alpha"]),
        beta=float(selected["beta"]),
    )

    output_dir = Path(output_dir)

    results.to_csv(
        output_dir / "evaluation_paths.csv",
        index=False
    )

    pd.DataFrame([aggregate]).to_csv(
        output_dir / "evaluation_summary.csv",
        index=False
    )

    pd.DataFrame(baselines).to_csv(
        output_dir / "evaluation_baselines.csv",
        index=False
    )

    print("\n=== OUT-OF-SAMPLE EVALUATION ===")

    print(pd.Series(aggregate).to_string())


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--paths", type=int, default=5
    )

    parser.add_argument(
        "--evaluation-paths",
        type=int, default=50
    )

    parser.add_argument(
        "--output",
        default="results/optimization"
    )

    args = parser.parse_args()

    grid, selected = run_optimization(
        n_paths=args.paths,
        output_dir=args.output
    )

    if selected is not None:

        evaluate_out_of_sample(
            selected,
            n_paths=args.evaluation_paths,
            output_dir=args.output
        )
