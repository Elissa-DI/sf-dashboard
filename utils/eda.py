# utils/eda.py
"""
Exploration/visualization helpers. These are for understanding data,
not for the final dashboard (the dashboard's charts live in app.py /
a future utils/charts.py once we build the Streamlit UI).
"""

import plotly.express as px
import pandas as pd


def plot_sales_over_time(df: pd.DataFrame, title: str = "Sales Over Time"):
    """
    Quick line chart of Sales vs Date. Used to visually check for
    weekly seasonality, gaps, or outliers before choosing a model.
    """
    fig = px.line(df, x="Date", y="Sales", title=title)
    fig.update_layout(xaxis_title="Date", yaxis_title="Sales")
    return fig