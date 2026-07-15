# models/holt_winters.py
"""
Holt-Winters Exponential Smoothing model.

Unlike Seasonal Naive, Holt-Winters actually models three components
of the series:
  - Level: the current baseline value
  - Trend: is demand generally rising or falling over time
  - Seasonality: the repeating weekly pattern

It's a good "first real model" because it's interpretable (you can
inspect the trend/seasonal components separately) and doesn't require
heavy tuning, unlike XGBoost or deep learning approaches.
"""

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


class HoltWintersForecaster:
    """Wraps statsmodels' ExponentialSmoothing with a simpler API."""

    def __init__(self, season_length: int = 7, trend: str = "add", seasonal: str = "add"):
        """
        Parameters
        ----------
        season_length : int
            Number of periods in one seasonal cycle (7 for weekly pattern
            in daily data).
        trend : str
            "add" (additive) or "mul" (multiplicative). Additive assumes
            the trend changes by a constant amount each period; use "mul"
            if growth looks proportional (percentage-based) instead.
        seasonal : str
            Same additive/multiplicative choice, but for the seasonal
            component. Retail seasonality is often multiplicative (holiday
            spikes scale with overall sales level), so "mul" is often a
            better fit than "add" for real sales data.
        """
        self.season_length = season_length
        self.trend = trend
        self.seasonal = seasonal
        self.model_ = None
        self.fitted_ = None

    def fit(self, train_df: pd.DataFrame, target_col: str = "Sales"):
        series = train_df.set_index("Date")[target_col]

        self.model_ = ExponentialSmoothing(
            series,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.season_length,
        )
        self.fitted_ = self.model_.fit()
        return self

    def predict(self, horizon: int) -> pd.Series:
        if self.fitted_ is None:
            raise RuntimeError("Call fit() before predict().")
        return self.fitted_.forecast(horizon)