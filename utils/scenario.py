# utils/scenario.py
"""
Scenario analysis: business what-if adjustments applied AFTER the model
forecast, never mixed into the model itself.

Why keep this separate: the model's job is to predict what WILL happen
based on historical patterns. The scenario slider represents a business
ASSUMPTION about the future ("what if we grow marketing spend 10%?")
that the historical data can't know about. Conflating the two would let
a business assumption masquerade as a data-driven prediction — a
distinction any Operations Manager or interviewer will care about.
"""

import pandas as pd


def apply_growth_scenario(forecast_df: pd.DataFrame, growth_pct: float) -> pd.DataFrame:
    """
    Apply a uniform percentage growth/decline on top of the model's
    forecast. E.g. growth_pct=10 scales every forecasted value up 10%.

    Applied to yhat and (if present) yhat_lower/yhat_upper so the
    confidence band scales consistently with the point forecast.
    """
    adjusted = forecast_df.copy()
    multiplier = 1 + (growth_pct / 100)

    for col in ["yhat", "yhat_lower", "yhat_upper", "forecast"]:
        if col in adjusted.columns:
            adjusted[col] = adjusted[col] * multiplier

    return adjusted