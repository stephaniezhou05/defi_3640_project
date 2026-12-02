
import pandas as pd
import plotly.express as px

from market import (
    MarketConfig,
    SCENARIOS,
    generate_market_path,
)


def plot_market_scenarios():

    config = MarketConfig(
        initial_price=3000,
        n_steps=168,
        seed=42
    )

    paths = pd.concat([
        generate_market_path(config, scenario)
        for scenario in SCENARIOS
    ], ignore_index=True)

    fig = px.line(
        paths,
        x="hour",
        y="market_price",
        color="scenario",
        title="DeFi Stress Lab | Market Stress Scenarios",
        labels={
            "hour": "Simulation Hour",
            "market_price": "ETH Price (USD)",
            "scenario": "Market Regime",
        },
        template="plotly_white",
    )

    fig.update_layout(
        height=600,
        hovermode="x unified",
        font=dict(size=13),
        legend_title_text="Market Scenario",
    )

    fig.add_hline(
        y=config.initial_price,
        line_dash="dash",
        line_color="gray",
        annotation_text="Initial ETH Price"
    )

    fig.write_html("market_scenarios.html")
    fig.show(renderer="browser")


if __name__ == "__main__":
    plot_market_scenarios()
