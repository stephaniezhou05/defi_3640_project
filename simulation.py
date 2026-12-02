
from dataclasses import dataclass

import numpy as np
import pandas as pd

from amm import ConstantProductAMM
from arbitrage import arbitrage_to_market

from market import (
    MarketConfig,
    generate_market_path,
)

from traders import (
    TraderConfig,
    generate_potential_orders,
    execute_ordinary_order,
)

from fee_strategies import (
    FeeConfig,
    STRATEGIES,
    calculate_fee,
    realized_volatility,
    liquidity_depletion,
)


@dataclass(frozen=True)
class SimulationConfig:

    initial_eth: float = 100.0
    initial_usdc: float = 300000.0

    # Fraction of standard pool depth
    liquidity_scale: float = 1.0

    # Check arbitrage after every ordinary trade
    arbitrage_after_each_trade: bool = True


def run_simulation(
    strategy: str = "fixed",
    scenario: str = "normal",
    market_config: MarketConfig = MarketConfig(),
    trader_config: TraderConfig = TraderConfig(),
    fee_config: FeeConfig = FeeConfig(),
    sim_config: SimulationConfig = SimulationConfig(),
    market_path=None,
    potential_orders=None,
):

    if strategy not in STRATEGIES:
        raise ValueError("Unknown strategy.")

    if sim_config.liquidity_scale <= 0:
        raise ValueError("Invalid liquidity scale.")

    if min(
        sim_config.initial_eth,
        sim_config.initial_usdc
    ) <= 0:
        raise ValueError("Reserves must be positive.")

    # -----------------------------------------
    # 1. Initialize market and ordinary traders
    # -----------------------------------------

    if market_path is None:

        market_path = generate_market_path(
            market_config,
            scenario
        )

    if potential_orders is None:

        potential_orders = generate_potential_orders(
            market_config.n_steps,
            trader_config,
            market_config.hours_per_step
        )

    orders_by_step = {
        step: group.to_dict("records")
        for step, group
        in potential_orders.groupby("step")
    }

    # -----------------------------------------
    # 2. Initialize AMM
    # -----------------------------------------

    scale = sim_config.liquidity_scale

    x0 = sim_config.initial_eth * scale
    y0 = sim_config.initial_usdc * scale

    amm = ConstantProductAMM(
        eth_reserve=x0,
        usdc_reserve=y0,
        fee=fee_config.base_fee
    )

    initial_price = float(
        market_path["market_price"].iloc[0]
    )

    if not np.isclose(
        amm.price, initial_price
    ):
        raise ValueError(
            "Initial AMM and market prices must match."
        )

    initial_value = x0 * initial_price + y0

    # Standard pool, before depth stress
    reference_liquidity = np.sqrt(
        sim_config.initial_eth
        * sim_config.initial_usdc
    )

    returns_history = []

    state_records = []
    trade_records = []

    cumulative_fees = 0.0
    cumulative_arb_profit = 0.0

    cumulative_ordinary_volume = 0.0
    cumulative_arb_volume = 0.0

    cumulative_ordinary_trades = 0
    cumulative_potential_trades = 0

    # -----------------------------------------
    # 3. Arbitrage execution helper
    # -----------------------------------------

    def execute_arbitrage(step, market_price):

        before_value = (
            amm.eth * market_price + amm.usdc
        )

        result = arbitrage_to_market(
            amm, market_price
        )

        if result["trade_amount"] == 0:

            return 0.0, 0.0, 0.0

        if result["direction"] == "Sell ETH into AMM":

            volume = (
                result["trade_amount"]
                * market_price
            )

        else:

            volume = result["trade_amount"]

        fee_revenue = volume * amm.fee

        profit = result["arbitrage_profit_usdc"]

        after_value = (
            amm.eth * market_price + amm.usdc
        )

        trade_records.append({
            "step": step,
            "agent": "arbitrage",
            "direction": result["direction"],
            "executed": True,
            "fee": amm.fee,
            "volume_usd": volume,
            "fee_revenue_usd": fee_revenue,
            "arbitrage_profit_usd": profit,
            "pool_value_change_usd":
                after_value - before_value,
            "amm_price_before":
                result["initial_amm_price"],
            "amm_price_after": amm.price,
        })

        return volume, fee_revenue, profit

    # -----------------------------------------
    # 4. Main event loop
    # -----------------------------------------

    for row in market_path.itertuples(index=False):

        step = int(row.step)
        market_price = float(row.market_price)

        step_fees = 0.0
        step_arb_profit = 0.0

        ordinary_volume = 0.0
        arb_volume = 0.0

        ordinary_trades = 0

        orders = orders_by_step.get(step, [])

        potential_trades = len(orders)

        current_liquidity = np.sqrt(amm.k)

        # Record pre-trade liquidity conditions
        depletion = liquidity_depletion(
            current_liquidity,
            reference_liquidity
        )

        if step > 0:

            returns_history.append(
                float(row.log_return)
            )

            # A. Update fee using observable information

            amm.fee = calculate_fee(
                strategy=strategy,
                config=fee_config,
                market_price=market_price,
                initial_price=initial_price,
                log_returns=returns_history,
                current_liquidity=current_liquidity,
                reference_liquidity=reference_liquidity
            )

            # B. Arbitrage after external price changes

            volume, fees, profit = execute_arbitrage(
                step, market_price
            )

            arb_volume += volume
            step_fees += fees
            step_arb_profit += profit

            # C. Process ordinary orders

            for order in orders:

                result = execute_ordinary_order(
                    amm,
                    order,
                    market_price,
                    trader_config
                )

                trade_records.append(result)

                if result["executed"]:

                    ordinary_trades += 1

                    ordinary_volume += (
                        result["volume_usd"]
                    )

                    step_fees += (
                        result["fee_revenue_usd"]
                    )

                    # D. Restore price alignment

                    if sim_config.arbitrage_after_each_trade:

                        volume, fees, profit = (
                            execute_arbitrage(
                                step, market_price
                            )
                        )

                        arb_volume += volume
                        step_fees += fees
                        step_arb_profit += profit

            # Final arbitrage check for batched mode

            if not sim_config.arbitrage_after_each_trade:

                volume, fees, profit = execute_arbitrage(
                    step, market_price
                )

                arb_volume += volume
                step_fees += fees
                step_arb_profit += profit

        # -------------------------------------
        # 5. Calculate financial performance
        # -------------------------------------

        cumulative_fees += step_fees

        cumulative_arb_profit += step_arb_profit

        cumulative_ordinary_volume += ordinary_volume
        cumulative_arb_volume += arb_volume

        cumulative_ordinary_trades += ordinary_trades
        cumulative_potential_trades += potential_trades

        lp_value = (
            amm.eth * market_price + amm.usdc
        )

        hodl_value = (
            x0 * market_price + y0
        )

        price_ratio = market_price / initial_price

        theoretical_il = (
            2 * np.sqrt(price_ratio)
            / (1 + price_ratio)
            - 1
        )

        state_records.append({
            "step": step,
            "hour": row.hour,

            "scenario": scenario,
            "strategy": strategy,

            "market_price": market_price,
            "amm_price": amm.price,

            "eth_reserve": amm.eth,
            "usdc_reserve": amm.usdc,

            "k": amm.k,
            "liquidity": np.sqrt(amm.k),
            "liquidity_depletion": depletion,

            "realized_volatility":
                realized_volatility(
                    returns_history,
                    fee_config.volatility_window
                ),

            "fee": amm.fee,

            "lp_value": lp_value,
            "hodl_value": hodl_value,

            "lp_return":
                lp_value / initial_value - 1,

            "hodl_return":
                hodl_value / initial_value - 1,

            "lp_vs_hodl_usd":
                lp_value - hodl_value,

            "lp_vs_hodl_pct":
                lp_value / hodl_value - 1,

            "theoretical_il": theoretical_il,

            "step_fee_revenue": step_fees,

            "cumulative_fee_revenue":
                cumulative_fees,

            "step_arbitrage_profit":
                step_arb_profit,

            "cumulative_arbitrage_profit":
                cumulative_arb_profit,

            "ordinary_volume": ordinary_volume,
            "arbitrage_volume": arb_volume,

            "cumulative_ordinary_volume":
                cumulative_ordinary_volume,

            "cumulative_arbitrage_volume":
                cumulative_arb_volume,

            "ordinary_trades": ordinary_trades,
            "potential_trades": potential_trades,

            "cumulative_ordinary_trades":
                cumulative_ordinary_trades,

            "cumulative_potential_trades":
                cumulative_potential_trades,

            "price_tracking_error":
                abs(amm.price / market_price - 1),
        })

    states = pd.DataFrame(state_records)

    trades = pd.DataFrame(trade_records)

    return states, trades


def compare_strategies(
    scenario: str = "normal",
    market_config: MarketConfig = MarketConfig(),
    trader_config: TraderConfig = TraderConfig(),
    fee_config: FeeConfig = FeeConfig(),
    sim_config: SimulationConfig = SimulationConfig(),
    strategies=STRATEGIES,
):

    # Generate randomness exactly once.

    market_path = generate_market_path(
        market_config,
        scenario
    )

    potential_orders = generate_potential_orders(
        market_config.n_steps,
        trader_config,
        market_config.hours_per_step
    )

    all_states = []
    all_trades = []

    for strategy in strategies:

        states, trades = run_simulation(
            strategy=strategy,
            scenario=scenario,
            market_config=market_config,
            trader_config=trader_config,
            fee_config=fee_config,
            sim_config=sim_config,
            market_path=market_path,
            potential_orders=potential_orders
        )

        trades["strategy"] = strategy
        trades["scenario"] = scenario

        all_states.append(states)
        all_trades.append(trades)

    return (
        pd.concat(all_states, ignore_index=True),
        pd.concat(all_trades, ignore_index=True)
    )


if __name__ == "__main__":

    states, trades = compare_strategies(
        scenario="flash_crash"
    )

    final = states.groupby(
        "strategy", sort=False
    ).tail(1)

    columns = [
        "strategy",
        "lp_value",
        "lp_vs_hodl_usd",
        "lp_vs_hodl_pct",
        "cumulative_fee_revenue",
        "cumulative_arbitrage_profit",
        "cumulative_ordinary_volume",
        "cumulative_ordinary_trades",
    ]

    print("\n=== FLASH CRASH RESULTS ===\n")

    print(
        final[columns]
        .round(4)
        .to_string(index=False)
    )

    states.to_csv(
        "simulation_states.csv",
        index=False
    )

    trades.to_csv(
        "simulation_trades.csv",
        index=False
    )

    print("\nSimulation results saved.")
