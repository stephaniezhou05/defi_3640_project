
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots


COLORS = {
    "fixed": "#64748B",
    "displacement": "#E69F00",
    "volatility": "#2563EB",
    "liquidity": "#9333EA",
    "hybrid": "#059669",
}


def plot_simulation_results(states):

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "LP Performance Relative to HODL",
            "Adaptive Transaction Fees",
            "Cumulative Fee Revenue",
            "Cumulative Ordinary Trading Volume",
            "Cumulative Arbitrage Extraction",
            "AMM Price Tracking Error",
        ),
        vertical_spacing=0.10,
        horizontal_spacing=0.10,
    )

    panels = [
        ("lp_vs_hodl_usd", 1, 1, 1),
        ("fee", 1, 2, 100),
        ("cumulative_fee_revenue", 2, 1, 1),
        ("cumulative_ordinary_volume", 2, 2, 1),
        ("cumulative_arbitrage_profit", 3, 1, 1),
        ("price_tracking_error", 3, 2, 100),
    ]

    for strategy, group in states.groupby(
        "strategy", sort=False
    ):

        for column, row, col, scale in panels:

            fig.add_trace(
                go.Scatter(
                    x=group["hour"],
                    y=group[column] * scale,
                    name=strategy.title(),
                    legendgroup=strategy,
                    showlegend=(row == 1 and col == 1),
                    mode="lines",
                    line=dict(
                        color=COLORS[strategy],
                        width=2.2
                    ),
                    hovertemplate=(
                        "Hour: %{x}<br>"
                        "Value: %{y:,.3f}"
                        "<extra></extra>"
                    ),
                ),
                row=row,
                col=col
            )

    fig.update_yaxes(
        title_text="USD", row=1, col=1
    )

    fig.update_yaxes(
        title_text="Fee (%)", row=1, col=2
    )

    fig.update_yaxes(
        title_text="USD", row=2, col=1
    )

    fig.update_yaxes(
        title_text="USD", row=2, col=2
    )

    fig.update_yaxes(
        title_text="USD", row=3, col=1
    )

    fig.update_yaxes(
        title_text="Error (%)", row=3, col=2
    )

    fig.update_xaxes(title_text="Simulation hour")

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray",
        row=1,
        col=1
    )

    scenario = states["scenario"].iloc[0]

    fig.update_layout(
        title=dict(
            text=(
                "DeFi Stress Lab | "
                + scenario.replace("_", " ").title()
            ),
            x=0.03,
            font=dict(size=24),
        ),
        height=1000,
        template="plotly_white",
        hovermode="x unified",
        font=dict(size=12),
        legend=dict(
            orientation="h",
            y=1.07,
            x=0,
        ),
        margin=dict(t=140, b=60, l=65, r=40)
    )

    fig.write_html(
        "integrated_simulation_dashboard.html"
    )

    fig.show(renderer="browser")

    return fig


def plot_strategy_tradeoff(states):

    final = states.groupby(
        "strategy", sort=False
    ).tail(1).copy()

    fig = px.scatter(
        final,
        x="cumulative_ordinary_volume",
        y="lp_vs_hodl_usd",
        color="strategy",
        text="strategy",
        size="cumulative_fee_revenue",
        color_discrete_map=COLORS,
        template="plotly_white",
        title="LP Performance vs. Trading Volume",
        labels={
            "cumulative_ordinary_volume":
                "Ordinary Trading Volume (USD)",
            "lp_vs_hodl_usd":
                "LP Performance Relative to HODL (USD)",
            "cumulative_fee_revenue":
                "Fee Revenue (USD)",
        },
    )

    fig.update_traces(
        textposition="top center"
    )

    fig.update_layout(
        height=600,
        showlegend=False
    )

    fig.write_html("strategy_tradeoff.html")

    fig.show(renderer="browser")

    return fig


if __name__ == "__main__":

    states = pd.read_csv(
        "simulation_states.csv"
    )

    plot_simulation_results(states)

    plot_strategy_tradeoff(states)
