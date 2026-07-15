# utils/charts.py
"""
Chart builders for the Streamlit dashboard. Kept separate from app.py
so chart logic is testable and reusable independent of the UI layer.
"""

import plotly.graph_objects as go
import pandas as pd


def plot_historical_vs_forecast(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    date_col: str = "Date",
    hist_value_col: str = "Sales",
    forecast_col: str = "yhat",
) -> go.Figure:
    """
    Combined chart: historical actuals as a solid line, forecast as a
    dashed line, with a shaded confidence band if available.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=historical_df[date_col], y=historical_df[hist_value_col],
        mode="lines", name="Historical", line=dict(color="#1f77b4"),
    ))

    fig.add_trace(go.Scatter(
        x=forecast_df[date_col], y=forecast_df[forecast_col],
        mode="lines", name="Forecast", line=dict(color="#ff7f0e", dash="dash"),
    ))

    # Confidence band — only present for Prophet forecasts
    if "yhat_upper" in forecast_df.columns and "yhat_lower" in forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_df[date_col], forecast_df[date_col][::-1]]),
            y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
            fill="toself", fillcolor="rgba(255,127,14,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Confidence Interval", showlegend=True,
        ))

    fig.update_layout(
        title="Historical Sales vs Forecast",
        xaxis_title="Date", yaxis_title="Sales",
        hovermode="x unified",
    )
    return fig