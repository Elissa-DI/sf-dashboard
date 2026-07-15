# utils/metrics.py
"""
Forecast accuracy metrics.

We use three complementary metrics because each tells a different
story — reporting only one can be misleading:
- MAE: average error in raw sales units (easy for a business person
  to interpret: "off by ~200 units on average")
- RMSE: like MAE but penalizes big misses harder (useful for spotting
  a model that's occasionally wildly wrong even if usually close)
- MAPE: percentage error (scale-independent — lets you compare
  forecast quality across stores with very different sales volumes)
"""

import numpy as np


def mean_absolute_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def root_mean_squared_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mean_absolute_percentage_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    # Avoid division-by-zero: Rossmann filters closed days already,
    # but guard anyway in case Sales is ever 0 on an open day.
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def evaluate_forecast(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Convenience wrapper returning all three metrics at once."""
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "MAPE": mean_absolute_percentage_error(actual, predicted),
    }