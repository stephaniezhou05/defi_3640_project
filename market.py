
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketConfig:
    initial_price: float = 3000.0
    n_steps: int = 168
    hours_per_step: float = 1.0
    annual_drift: float = 0.0
    annual_volatility: float = 0.50
    shock_step: int = 72
    shock_size: float = -0.30
    seed: int = 42


SCENARIOS = (
    "normal",
    "high_volatility",
    "flash_crash",
    "bull_market",
    "bear_market",
    "volatility_clustering",
    "recovery",
)


def generate_market_path(
    config: MarketConfig,
    scenario: str = "normal"
) -> pd.DataFrame:

    if scenario not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    if config.initial_price <= 0:
        raise ValueError("Initial price must be positive.")

    if config.n_steps < 2:
        raise ValueError("At least two steps are required.")

    if config.hours_per_step <= 0:
        raise ValueError("Time interval must be positive.")

    if config.annual_volatility < 0:
        raise ValueError("Volatility cannot be negative.")

    if config.shock_size <= -1:
        raise ValueError("Shock must be greater than -100%.")

    rng = np.random.default_rng(config.seed)

    n = config.n_steps
    dt = config.hours_per_step / (365 * 24)

    mu = np.full(n, config.annual_drift, dtype=float)
    sigma = np.full(n, config.annual_volatility, dtype=float)
    jumps = np.zeros(n)

    shock_idx = config.shock_step - 1

    if scenario in ("flash_crash", "recovery"):
        if not 0 <= shock_idx < n:
            raise ValueError(
                "shock_step must be between 1 and n_steps."
            )

    # Configure market regimes
    if scenario == "high_volatility":
        sigma *= 2.5

    elif scenario == "flash_crash":
        jumps[shock_idx] = np.log1p(config.shock_size)

        end = min(shock_idx + 24, n)
        sigma[shock_idx:end] *= 3.0

    elif scenario == "bull_market":
        mu[:] = 3.0

    elif scenario == "bear_market":
        mu[:] = -3.0

    elif scenario == "volatility_clustering":
        start = n // 3
        end = 2 * n // 3
        sigma[start:end] *= 4.0

    elif scenario == "recovery":
        jumps[shock_idx] = np.log1p(config.shock_size)

        remaining = n - shock_idx - 1

        if remaining > 0:
            recovery_return = (
                -0.75 * np.log1p(config.shock_size)
            )

            mu[shock_idx + 1:] += (
                recovery_return / (remaining * dt)
            )

    # Generate stochastic log returns
    z = rng.standard_normal(n)

    log_returns = (
        (mu - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * z
        + jumps
    )

    prices = np.concatenate([
        [config.initial_price],
        config.initial_price * np.exp(
            np.cumsum(log_returns)
        )
    ])

    df = pd.DataFrame({
        "step": np.arange(n + 1),
        "hour": np.arange(n + 1) * config.hours_per_step,
        "market_price": prices,
        "log_return": np.concatenate([
            [0.0], log_returns
        ]),
        "annual_volatility": np.concatenate([
            [config.annual_volatility], sigma
        ]),
        "jump": np.concatenate([[0.0], jumps]),
        "scenario": scenario,
    })

    return df


if __name__ == "__main__":

    config = MarketConfig()

    for scenario in SCENARIOS:

        path = generate_market_path(
            config,
            scenario=scenario
        )

        initial = path["market_price"].iloc[0]
        final = path["market_price"].iloc[-1]

        total_return = final / initial - 1

        print(
            f"{scenario:25s} "
            f"Final: ${final:,.2f} | "
            f"Return: {total_return:+.2%}"
        )

    print("\nMarket simulation completed.")
