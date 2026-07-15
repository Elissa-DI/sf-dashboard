# utils/split.py
"""
Chronological train/test splitting for time series.

Regular scikit-learn train_test_split() shuffles rows randomly, which
is WRONG for time series: it would let a model train on data from
AFTER the point it's supposed to predict, silently inflating accuracy
during development while failing in the real world. We always split by
time — train on earlier dates, test on the most recent block.
"""

import pandas as pd


def train_test_split_by_date(
    df: pd.DataFrame, test_size_days: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a time-sorted dataframe into train/test sets by holding out
    the most recent `test_size_days` days as the test set.

    Parameters
    ----------
    df : pd.DataFrame
        Must be sorted by Date ascending (clean_sales_data already does this).
    test_size_days : int
        Number of most recent days to hold out for testing. 42 (~6 weeks)
        gives Holt-Winters/Prophet enough test points to evaluate weekly
        seasonality reliably without leaving too little to train on.

    Returns
    -------
    (train_df, test_df) : tuple of DataFrames
    """
    split_date = df["Date"].max() - pd.Timedelta(days=test_size_days)

    train_df = df[df["Date"] <= split_date].reset_index(drop=True)
    test_df = df[df["Date"] > split_date].reset_index(drop=True)

    return train_df, test_df