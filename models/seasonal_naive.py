# models/seasonal_naive.py
"""
Seasonal Naive forecasting model.

Baseline model: assumes the value `season_length` days ago repeats.
For daily retail data with a weekly cycle, season_length=7 means
"today's forecast = value from the same weekday last week."

This is intentionally simple. Its purpose is to give every more
sophisticated model (Holt-Winters, Prophet) a bar to clear. If a
complex model can't beat Seasonal Naive, it isn't earning its
complexity.
"""

import pandas as pd
import numpy as np


class SeasonalNaiveForecaster:
    """A minimal seasonal naive forecaster with a scikit-learn-like API."""

    def __init__(self, season_length: int = 7):
        self.season_length = season_length
        self.history_ = None  # set during fit()

    def fit(self, train_df: pd.DataFrame, target_col: str = "Sales"):
        """
        Store the training series. Seasonal Naive doesn't "learn"
        parameters in the traditional ML sense — it just remembers
        the most recent `season_length` values to repeat forward.
        """
        self.target_col = target_col
        self.history_ = train_df[target_col].values[-self.season_length:]
        return self

    def predict(self, horizon: int) -> np.ndarray:
        """
        Forecast `horizon` steps ahead by tiling the last observed
        season on repeat.

        Example: if season_length=7 and horizon=14, we repeat the
        last 7 known values twice to cover 14 days.
        """
        if self.history_ is None:
            raise RuntimeError("Call fit() before predict().")

        repeats = int(np.ceil(horizon / self.season_length))
        tiled = np.tile(self.history_, repeats)
        return tiled[:horizon]