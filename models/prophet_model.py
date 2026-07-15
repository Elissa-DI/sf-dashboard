# models/prophet_model.py
"""
Facebook Prophet wrapper.

Prophet decomposes a series into trend + seasonality + holiday effects
using a Bayesian curve-fitting approach, and — unlike Holt-Winters —
natively outputs confidence intervals, which is why it's the model
we'll use for the dashboard's uncertainty band.
"""

import pandas as pd
from prophet import Prophet


class ProphetForecaster:
    """Wraps Prophet with a consistent fit/predict API matching our
    other models, so app.py can swap models without special-casing."""

    def __init__(self, weekly_seasonality: bool = True, yearly_seasonality: bool = True):
        self.model_ = Prophet(
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
            daily_seasonality=False,  # daily-within-day noise isn't meaningful here
        )
        self.last_train_date_ = None

    def fit(self, train_df: pd.DataFrame, target_col: str = "Sales"):
        # Prophet requires columns named exactly 'ds' (date) and 'y' (value)
        prophet_df = train_df[["Date", target_col]].rename(
            columns={"Date": "ds", target_col: "y"}
        )
        self.model_.fit(prophet_df)
        self.last_train_date_ = train_df["Date"].max()
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        """
        Returns a DataFrame with columns: Date, yhat, yhat_lower, yhat_upper
        (the confidence interval — this is what feeds the dashboard's band).
        """
        future = self.model_.make_future_dataframe(periods=horizon)
        forecast = self.model_.predict(future)

        # Only keep the forecasted (future) rows, not the historical fit
        result = forecast[forecast["ds"] > self.last_train_date_][
            ["ds", "yhat", "yhat_lower", "yhat_upper"]
        ].rename(columns={"ds": "Date"})

        return result.reset_index(drop=True)