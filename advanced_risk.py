
import numpy as np
import pandas as pd


def maximum_drawdown(values):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        raise ValueError("Empty portfolio series.")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite portfolio values.")

    if np.any(values <= 0):
        raise ValueError("Portfolio values must be positive.")

    running_peak = np.maximum.accumulate(values)

    drawdowns = 1 - values / running_peak

    return float(drawdowns.max())


def value_at_risk(losses, confidence=0.95):

    losses = np.asarray(losses, dtype=float)

    if len(losses) == 0:
        raise ValueError("Empty loss distribution.")

    if not np.isfinite(losses).all():
        raise ValueError("Non-finite losses.")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    return float(
        np.quantile(losses, confidence)
    )


def conditional_value_at_risk(
    losses,
    confidence=0.95
):

    losses = np.asarray(losses, dtype=float)

    if len(losses) == 0:
        raise ValueError("Empty loss distribution.")

    if not np.isfinite(losses).all():
        raise ValueError("Non-finite losses.")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    # Average the worst tail, allowing fractional
    # weight on the boundary observation.

    ordered = np.sort(losses)[::-1]

    tail_size = (1 - confidence) * len(ordered)

    if np.isclose(
        tail_size, round(tail_size),
        rtol=0, atol=1e-10
    ):
        tail_size = float(round(tail_size))

    if tail_size <= 0:
        return float(ordered[0])

    whole = int(np.floor(tail_size))

    fraction = tail_size - whole

    total = ordered[:whole].sum()

    if fraction > 0 and whole < len(ordered):
        total += fraction * ordered[whole]

    return float(total / tail_size)


def annualized_volatility(
    values,
    hours_per_step=1.0
):

    values = np.asarray(values, dtype=float)

    if hours_per_step <= 0:
        raise ValueError("Invalid time interval.")

    if np.any(values <= 0):
        raise ValueError("Values must be positive.")

    log_returns = np.diff(np.log(values))

    if len(log_returns) < 2:
        return 0.0

    periods_per_year = 365 * 24 / hours_per_step

    return float(
        np.std(log_returns, ddof=1)
        * np.sqrt(periods_per_year)
    )


def weighted_average(values, weights):

    values = np.asarray(values, dtype=float)

    weights = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    if not valid.any():
        return np.nan

    return float(
        np.average(
            values[valid],
            weights=weights[valid]
        )
    )


def summarize_path(
    states,
    trades,
    hours_per_step=1.0
):

    states = states.sort_values("step")

    initial = states.iloc[0]
    final = states.iloc[-1]

    initial_value = float(initial["lp_value"])

    potential = int(
        final["cumulative_potential_trades"]
    )

    executed = int(
        final["cumulative_ordinary_trades"]
    )

    ordinary_volume = float(
        final["cumulative_ordinary_volume"]
    )

    arb_volume = float(
        final["cumulative_arbitrage_volume"]
    )

    total_volume = ordinary_volume + arb_volume

    if not trades.empty:

        ordinary = trades[
            (trades["agent"] == "ordinary")
            & (trades["executed"] == True)
        ]

    else:

        ordinary = pd.DataFrame()

    if ordinary.empty:

        average_slippage = np.nan

        average_market_cost = np.nan

    else:

        average_slippage = weighted_average(
            ordinary["slippage"],
            ordinary["volume_usd"]
        )

        average_market_cost = weighted_average(
            ordinary["execution_cost_vs_market"],
            ordinary["volume_usd"]
        )

    lp_values = states["lp_value"].to_numpy()

    active_states = states[
        states["step"] > 0
    ]

    tracking_errors = active_states[
        "price_tracking_error"
    ]

    lp_return = float(final["lp_return"])

    relative_return = float(
        final["lp_vs_hodl_pct"]
    )

    return {

        "strategy": final["strategy"],

        "scenario": final["scenario"],

        "initial_value": initial_value,

        "final_lp_value": float(
            final["lp_value"]
        ),

        "final_hodl_value": float(
            final["hodl_value"]
        ),

        "lp_return": lp_return,

        "hodl_return": float(
            final["hodl_return"]
        ),

        "lp_loss": -lp_return,

        "relative_return": relative_return,

        "relative_loss": -relative_return,

        "lp_vs_hodl_usd": float(
            final["lp_vs_hodl_usd"]
        ),

        "lp_vs_hodl_initial_pct": float(
            final["lp_vs_hodl_usd"]
            / initial_value
        ),

        "theoretical_il": float(
            final["theoretical_il"]
        ),

        "max_drawdown": maximum_drawdown(
            lp_values
        ),

        "annualized_volatility":
            annualized_volatility(
                lp_values,
                hours_per_step
            ),

        "fee_revenue": float(
            final["cumulative_fee_revenue"]
        ),

        "fee_yield": float(
            final["cumulative_fee_revenue"]
            / initial_value
        ),

        "arbitrage_profit": float(
            final["cumulative_arbitrage_profit"]
        ),

        "arbitrage_extraction_pct": float(
            final["cumulative_arbitrage_profit"]
            / initial_value
        ),

        "ordinary_volume": ordinary_volume,

        "arbitrage_volume": arb_volume,

        "total_volume": total_volume,

        "pool_turnover": (
            total_volume / initial_value
        ),

        "potential_orders": potential,

        "executed_orders": executed,

        "acceptance_rate": (
            executed / potential
            if potential > 0 else np.nan
        ),

        "weighted_slippage": average_slippage,

        "weighted_market_cost":
            average_market_cost,

        "tracking_rmse": float(
            np.sqrt(
                np.mean(tracking_errors**2)
            )
        ),

        "tracking_max": float(
            tracking_errors.max()
        ),

        "mean_fee": float(
            active_states["fee"].mean()
        ),

        "max_fee": float(
            active_states["fee"].max()
        ),

        "liquidity_growth": float(
            final["liquidity"]
            / initial["liquidity"] - 1
        ),
    }


def summarize_monte_carlo(results):

    group_columns = [
        "scenario",
        "liquidity_scale",
        "fee_sensitivity",
        "strategy",
    ]

    records = []

    for keys, group in results.groupby(
        group_columns, sort=False
    ):

        record = dict(
            zip(group_columns, keys)
        )

        record.update({

            "n_paths": len(group),

            "mean_lp_return":
                group["lp_return"].mean(),

            "mean_relative_return":
                group["relative_return"].mean(),

            "mean_lp_vs_hodl_usd":
                group["lp_vs_hodl_usd"].mean(),

            "std_relative_return":
                group["relative_return"].std(),

            "var_95": value_at_risk(
                group["lp_loss"]
            ),

            "cvar_95":
                conditional_value_at_risk(
                    group["lp_loss"]
                ),

            "relative_var_95":
                value_at_risk(
                    group["relative_loss"]
                ),

            "relative_cvar_95":
                conditional_value_at_risk(
                    group["relative_loss"]
                ),

            "mean_max_drawdown":
                group["max_drawdown"].mean(),

            "mean_annualized_volatility":
                group["annualized_volatility"].mean(),

            "mean_fee_revenue":
                group["fee_revenue"].mean(),

            "mean_arbitrage_profit":
                group["arbitrage_profit"].mean(),

            "mean_ordinary_volume":
                group["ordinary_volume"].mean(),

            "mean_acceptance_rate":
                group["acceptance_rate"].mean(),

            "mean_weighted_slippage":
                group["weighted_slippage"].mean(),

            "mean_market_cost":
                group["weighted_market_cost"].mean(),

            "mean_tracking_rmse":
                group["tracking_rmse"].mean(),

            "mean_fee":
                group["mean_fee"].mean(),

            "probability_beat_hodl":
                (
                    group["relative_return"] > 0
                ).mean(),
        })

        records.append(record)

    return pd.DataFrame(records)


if __name__ == "__main__":

    states = pd.read_csv(
        "simulation_states.csv"
    )

    trades = pd.read_csv(
        "simulation_trades.csv"
    )

    summaries = []

    for strategy, group in states.groupby(
        "strategy", sort=False
    ):

        trade_subset = trades[
            trades["strategy"] == strategy
        ]

        summaries.append(
            summarize_path(
                group, trade_subset
            )
        )

    summary = pd.DataFrame(summaries)

    columns = [
        "strategy",
        "lp_return",
        "relative_return",
        "max_drawdown",
        "weighted_slippage",
        "tracking_rmse",
        "acceptance_rate",
    ]

    print("\n=== ADVANCED RISK METRICS ===\n")

    print(
        summary[columns]
        .round(5)
        .to_string(index=False)
    )

    summary.to_csv(
        "single_path_risk_summary.csv",
        index=False
    )
