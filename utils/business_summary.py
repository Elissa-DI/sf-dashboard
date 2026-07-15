# utils/business_summary.py
"""
Translates model output into plain-English business language.
Audience is an Operations Manager, not a data scientist — no MAPE,
no "seasonal decomposition," just what it means for stocking decisions.
"""

import pandas as pd


def generate_summary(
    forecast_df: pd.DataFrame,
    historical_avg: float,
    mape: float | None,
    growth_pct: float,
    forecast_col: str = "yhat",
) -> str:
    """
    Build a short narrative paragraph summarizing the forecast.
    """
    next_period_value = forecast_df[forecast_col].iloc[0]
    period_end_value = forecast_df[forecast_col].iloc[-1]

    trend_word = "increase" if period_end_value > historical_avg else "decrease"

    lines = []
    lines.append(
        f"Demand is expected to {trend_word} relative to recent historical "
        f"averages over the forecast period."
    )
    lines.append(
        f"Current forecast suggests approximately **{next_period_value:,.0f} units** "
        f"in the next period."
    )

    if mape is not None:
        lines.append(f"Forecasts are typically accurate within about **{mape:.1f}%**.")

    if growth_pct != 0:
        direction = "growth" if growth_pct > 0 else "decline"
        lines.append(
            f"This scenario assumes an additional **{abs(growth_pct):.0f}% {direction}** "
            f"on top of the model's baseline prediction."
        )

    if trend_word == "increase":
        lines.append("**Recommendation:** Consider increasing inventory ahead of rising demand.")
    else:
        lines.append("**Recommendation:** Consider reducing inventory commitments to avoid overstock.")

    return "\n\n".join(lines)