
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TraderConfig:
    arrival_rate: float = 20.0
    median_trade_usd: float = 1000.0
    trade_size_sigma: float = 0.8
    max_trade_usd: float = 20000.0

    buy_probability: float = 0.5

    base_fee: float = 0.003
    fee_sensitivity: float = 100.0

    seed: int = 2026


def participation_probability(
    fee: float,
    config: TraderConfig
) -> float:

    if not 0 <= fee < 1:
        raise ValueError("Invalid transaction fee.")

    if config.fee_sensitivity < 0:
        raise ValueError("Sensitivity must be nonnegative.")

    excess_fee = max(fee - config.base_fee, 0.0)

    return float(
        np.exp(
            -config.fee_sensitivity * excess_fee
        )
    )


def generate_potential_orders(
    n_steps: int,
    config: TraderConfig,
    hours_per_step: float = 1.0
) -> pd.DataFrame:

    if n_steps < 1 or hours_per_step <= 0:
        raise ValueError("Invalid simulation horizon.")

    if config.arrival_rate < 0:
        raise ValueError("Arrival rate cannot be negative.")

    if config.median_trade_usd <= 0:
        raise ValueError("Trade size must be positive.")

    if config.max_trade_usd <= 0:
        raise ValueError("Maximum trade size must be positive.")

    if config.trade_size_sigma < 0:
        raise ValueError("Invalid trade-size volatility.")

    if not 0 <= config.buy_probability <= 1:
        raise ValueError("Invalid buy probability.")

    rng = np.random.default_rng(config.seed)

    records = []
    order_id = 0

    for step in range(1, n_steps + 1):

        n_orders = rng.poisson(
            config.arrival_rate * hours_per_step
        )

        for _ in range(n_orders):

            direction = (
                "buy"
                if rng.random() < config.buy_probability
                else "sell"
            )

            notional = rng.lognormal(
                mean=np.log(config.median_trade_usd),
                sigma=config.trade_size_sigma
            )

            notional = min(
                notional,
                config.max_trade_usd
            )

            records.append({
                "order_id": order_id,
                "step": step,
                "direction": direction,
                "notional_usd": notional,
                "decision_threshold": rng.random(),
            })

            order_id += 1

    columns = [
        "order_id",
        "step",
        "direction",
        "notional_usd",
        "decision_threshold",
    ]

    return pd.DataFrame(records, columns=columns)


def execute_ordinary_order(
    amm,
    order,
    market_price: float,
    config: TraderConfig
) -> dict:

    if market_price <= 0:
        raise ValueError("Invalid market price.")

    fee = amm.fee
    notional = float(order["notional_usd"])
    direction = order["direction"]

    if notional <= 0:
        raise ValueError("Invalid trade size.")

    if direction not in ("buy", "sell"):
        raise ValueError("Invalid trade direction.")

    probability = participation_probability(
        fee, config
    )

    executed = (
        order["decision_threshold"] < probability
    )

    price_before = amm.price
    k_before = amm.k

    result = {
        "order_id": order["order_id"],
        "step": order["step"],
        "agent": "ordinary",
        "direction": direction,
        "requested_notional_usd": notional,
        "executed": executed,
        "fee": fee,
        "participation_probability": probability,
        "volume_usd": 0.0,
        "fee_revenue_usd": 0.0,
        "execution_price": np.nan,
        "slippage": np.nan,
        "execution_cost_vs_market": np.nan,
        "amm_price_before": price_before,
        "amm_price_after": price_before,
        "k_before": k_before,
        "k_after": k_before,
    }

    if not executed:
        return result

    if direction == "buy":

        usdc_in = notional

        eth_out = amm.buy_eth(usdc_in)

        execution_price = usdc_in / eth_out

        slippage = (
            execution_price / price_before - 1
        )

        market_cost = (
            execution_price / market_price - 1
        )

        fee_revenue = usdc_in * fee

    else:

        eth_in = notional / market_price

        usdc_out = amm.sell_eth(eth_in)

        execution_price = usdc_out / eth_in

        slippage = (
            1 - execution_price / price_before
        )

        market_cost = (
            1 - execution_price / market_price
        )

        fee_revenue = eth_in * fee * market_price

    result.update({
        "volume_usd": notional,
        "fee_revenue_usd": fee_revenue,
        "execution_price": execution_price,
        "slippage": slippage,
        "execution_cost_vs_market": market_cost,
        "amm_price_after": amm.price,
        "k_after": amm.k,
    })

    return result


if __name__ == "__main__":

    from amm import ConstantProductAMM

    config = TraderConfig()

    orders = generate_potential_orders(
        n_steps=168,
        config=config
    )

    print("Potential orders:", len(orders))

    print("\nFirst five orders:")
    print(orders.head().to_string(index=False))

    print("\nFee sensitivity comparison:")

    for fee in [0.003, 0.005, 0.007, 0.01]:

        probability = participation_probability(
            fee, config
        )

        accepted = (
            orders["decision_threshold"]
            < probability
        )

        print(
            f"Fee: {fee:.2%} | "
            f"Participation: {accepted.mean():.2%} | "
            f"Orders: {accepted.sum():,}"
        )

    amm = ConstantProductAMM()

    result = execute_ordinary_order(
        amm,
        orders.iloc[0],
        market_price=3000,
        config=config
    )

    print("\nExample trade:")

    for key, value in result.items():
        print(f"{key}: {value}")
