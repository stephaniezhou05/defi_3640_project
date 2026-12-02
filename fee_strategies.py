
from dataclasses import dataclass

import numpy as np


STRATEGIES = (
    "fixed",
    "displacement",
    "volatility",
    "liquidity",
    "hybrid",
)


@dataclass(frozen=True)
class FeeConfig:
    base_fee: float = 0.003
    min_fee: float = 0.003
    max_fee: float = 0.01

    volatility_window: int = 24

    displacement_sensitivity: float = 0.04
    volatility_sensitivity: float = 0.30
    liquidity_sensitivity: float = 0.015


def realized_volatility(
    log_returns,
    window: int = 24
) -> float:

    if window < 1:
        raise ValueError("Window must be positive.")

    returns = np.asarray(
        log_returns, dtype=float
    )[-window:]

    if len(returns) == 0:
        return 0.0

    if not np.isfinite(returns).all():
        raise ValueError("Non-finite returns.")

    return float(
        np.sqrt(np.mean(returns**2))
    )


def liquidity_depletion(
    current_liquidity: float,
    reference_liquidity: float
) -> float:

    if current_liquidity <= 0:
        raise ValueError("Liquidity must be positive.")

    if reference_liquidity <= 0:
        raise ValueError(
            "Reference liquidity must be positive."
        )

    return float(
        np.clip(
            1 - current_liquidity / reference_liquidity,
            0.0,
            1.0
        )
    )


def calculate_fee(
    strategy: str,
    config: FeeConfig,
    market_price: float,
    initial_price: float,
    log_returns,
    current_liquidity: float,
    reference_liquidity: float
) -> float:

    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")

    if market_price <= 0 or initial_price <= 0:
        raise ValueError("Prices must be positive.")

    if not (
        0 <= config.min_fee
        <= config.base_fee
        <= config.max_fee < 1
    ):
        raise ValueError("Invalid fee configuration.")

    if min(
        config.displacement_sensitivity,
        config.volatility_sensitivity,
        config.liquidity_sensitivity
    ) < 0:
        raise ValueError(
            "Fee sensitivities must be nonnegative."
        )

    displacement = abs(
        np.log(market_price / initial_price)
    )

    volatility = realized_volatility(
        log_returns,
        config.volatility_window
    )

    depletion = liquidity_depletion(
        current_liquidity,
        reference_liquidity
    )

    fee = config.base_fee

    if strategy == "displacement":

        fee += (
            config.displacement_sensitivity
            * displacement
        )

    elif strategy == "volatility":

        fee += (
            config.volatility_sensitivity
            * volatility
        )

    elif strategy == "liquidity":

        fee += (
            config.liquidity_sensitivity
            * depletion
        )

    elif strategy == "hybrid":

        fee += (
            config.volatility_sensitivity
            * volatility
            + config.liquidity_sensitivity
            * depletion
        )

    return float(
        np.clip(
            fee,
            config.min_fee,
            config.max_fee
        )
    )


if __name__ == "__main__":

    config = FeeConfig()

    scenarios = {
        "Calm market": {
            "returns": [0.001] * 24,
            "price": 3020,
            "liquidity": 100,
        },
        "High volatility": {
            "returns": [0.02, -0.02] * 12,
            "price": 3000,
            "liquidity": 100,
        },
        "Liquidity shortage": {
            "returns": [0.001] * 24,
            "price": 3000,
            "liquidity": 50,
        },
        "Combined stress": {
            "returns": [0.02, -0.02] * 12,
            "price": 2400,
            "liquidity": 50,
        },
    }

    for name, state in scenarios.items():

        print(f"\n--- {name} ---")

        for strategy in STRATEGIES:

            fee = calculate_fee(
                strategy=strategy,
                config=config,
                market_price=state["price"],
                initial_price=3000,
                log_returns=state["returns"],
                current_liquidity=state["liquidity"],
                reference_liquidity=100
            )

            print(f"{strategy:15s}: {fee:.4%}")
