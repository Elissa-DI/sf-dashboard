# models/model_factory.py
"""
Model registry.

Adding a new model later (SARIMA, XGBoost) means writing a wrapper class
with fit()/predict() and registering it here — app.py never needs to
change. This is the Open/Closed Principle in practice: open for
extension, closed for modification.
"""

from models.seasonal_naive import SeasonalNaiveForecaster
from models.holt_winters import HoltWintersForecaster
from models.prophet_model import ProphetForecaster

MODEL_REGISTRY = {
    "Seasonal Naive": lambda: SeasonalNaiveForecaster(season_length=7),
    "Holt-Winters": lambda: HoltWintersForecaster(season_length=7, trend="add", seasonal="mul"),
    "Prophet": lambda: ProphetForecaster(),
    # Future models slot in here, e.g.:
    # "SARIMA": lambda: SarimaForecaster(order=(1,1,1), seasonal_order=(1,1,1,7)),
    # "XGBoost": lambda: XGBoostForecaster(lags=[1,7,14]),
}


def get_model(name: str):
    """Factory function: returns a fresh, unfitted model instance."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]()