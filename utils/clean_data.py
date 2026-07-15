# utils/clean_data.py
"""
Cleaning logic for raw Rossmann sales data.
"""

import pandas as pd


def clean_sales_data(df: pd.DataFrame, store_id: int) -> pd.DataFrame:
    """
    Clean raw Rossmann sales data and filter to a single store.

    Steps:
    - Convert Date to datetime
    - Relabel StateHoliday "0" -> "none" and cast to category
    - Keep only rows where the store was open (closed days have Sales=0
      by definition and would bias a forecasting model)
    - Sort chronologically, reset index
    """
    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])

    df["StateHoliday"] = df["StateHoliday"].replace("0", "none")
    df["StateHoliday"] = df["StateHoliday"].astype("category")

    cleaned = (
        df[(df["Store"] == store_id) & (df["Open"] == 1)]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    return cleaned