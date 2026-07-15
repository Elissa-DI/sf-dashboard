# utils/data_loader.py
"""
Utility functions for loading raw Rossmann data.
"""

import pandas as pd
from pathlib import Path


def load_raw_sales_data(data_dir: str = "data") -> pd.DataFrame:
    """
    Load raw Rossmann training data. dtype is forced on StateHoliday
    to prevent the mixed-type DtypeWarning at the source.
    """
    csv_path = Path(data_dir) / "train.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find {csv_path}. Download train.csv from Kaggle "
            f"and place it in the data/ folder."
        )

    df = pd.read_csv(csv_path, dtype={"StateHoliday": str}, low_memory=False)
    return df