# app.py
"""
Sales Forecasting Dashboard — Streamlit entry point.

Kept intentionally thin: this file wires UI widgets to functions in
utils/ and models/. No cleaning, modeling, or business logic lives
here directly — that's what makes the codebase testable and lets us
add models/features without app.py becoming unmanageable.
"""

import streamlit as st
import pandas as pd

from utils.clean_data import clean_sales_data
from utils.split import train_test_split_by_date
from utils.metrics import evaluate_forecast
from utils.scenario import apply_growth_scenario
from utils.business_summary import generate_summary
from utils.charts import plot_historical_vs_forecast
from models.model_factory import get_model, MODEL_REGISTRY

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")
st.title("📈 Sales Forecasting Dashboard")


# --- Cached data loading: cache_data because this returns a DataFrame
# (serializable data). Streamlit re-runs the whole script on every
# interaction, so without caching we'd re-read the CSV on every slider move.
@st.cache_data
def load_and_clean(uploaded_file, store_id: int) -> pd.DataFrame:
    raw_df = pd.read_csv(uploaded_file, dtype={"StateHoliday": str}, low_memory=False)
    return clean_sales_data(raw_df, store_id=store_id)


# --- Sidebar: all user controls live here ---
st.sidebar.header("Configuration")

uploaded_file = st.sidebar.file_uploader("Upload Rossmann-format CSV", type="csv")

if uploaded_file is None:
    st.info("👈 Upload a CSV (Rossmann train.csv format) to get started.")
    st.stop()  # halts execution cleanly until a file is provided

store_id = st.sidebar.number_input("Store ID", min_value=1, value=1, step=1)

with st.spinner("Loading and cleaning data..."):
    try:
        df = load_and_clean(uploaded_file, store_id)
    except Exception as e:
        st.error(f"Failed to load/clean data: {e}")
        st.stop()

if df.empty:
    st.warning(f"No open-day records found for Store {store_id}. Try a different store ID.")
    st.stop()

model_name = st.sidebar.selectbox("Forecast Model", list(MODEL_REGISTRY.keys()))
horizon = st.sidebar.slider("Forecast Horizon (days)", min_value=7, max_value=90, value=30)
growth_pct = st.sidebar.slider(
    "Scenario: Expected Growth %", min_value=-30, max_value=30, value=0,
    help="Business what-if adjustment applied on top of the model's prediction.",
)

# --- Data preview & summary ---
st.subheader("Data Preview")
col1, col2 = st.columns([2, 1])

with col1:
    st.dataframe(df.tail(10), use_container_width=True)

with col2:
    st.metric("Total Records", len(df))
    st.metric("Date Range (days)", (df["Date"].max() - df["Date"].min()).days)
    missing = df.isnull().sum().sum()
    st.metric("Missing Values", int(missing))
    if missing > 0:
        st.warning("Missing values detected — consider cleaning before forecasting.")

# --- Train/test split for evaluation ---
train_df, test_df = train_test_split_by_date(df, test_size_days=min(42, len(df) // 4))

# --- Fit model and forecast ---
with st.spinner(f"Fitting {model_name}..."):
    try:
        model = get_model(model_name)
        model.fit(train_df)

        # Evaluate on held-out test set first (for the metrics section)
        test_preds = model.predict(horizon=len(test_df))
        if isinstance(test_preds, pd.DataFrame):
            test_preds_values = test_preds["yhat"].values
        else:
            test_preds_values = (
                test_preds.values if hasattr(test_preds, "values") else test_preds
            )
        metrics = evaluate_forecast(test_df["Sales"].values, test_preds_values)

        # Refit on FULL data for the actual forward-looking forecast.
        # Use a fresh instance rather than refitting `model` in place —
        # Prophet's underlying Stan backend only allows fitting a given
        # Prophet() object once, so reusing it here would raise
        # "Prophet object can only be fit once."
        model = get_model(model_name)
        model.fit(df)
        raw_forecast = model.predict(horizon=horizon)

        # Normalize output shape across models into a consistent DataFrame
        if isinstance(raw_forecast, pd.DataFrame):
            forecast_df = raw_forecast
        else:
            future_dates = pd.date_range(
                start=df["Date"].max() + pd.Timedelta(days=1), periods=horizon
            )
            forecast_df = pd.DataFrame({"Date": future_dates, "yhat": raw_forecast})

    except Exception as e:
        st.error(f"Model fitting failed: {e}")
        st.stop()

# --- Apply scenario adjustment ---
scenario_forecast = apply_growth_scenario(forecast_df, growth_pct)

# --- Forecast metrics ---
st.subheader("Model Accuracy (on held-out test data)")
m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"{metrics['MAE']:,.0f}")
m2.metric("RMSE", f"{metrics['RMSE']:,.0f}")
m3.metric("MAPE", f"{metrics['MAPE']:.1f}%")

# --- Chart ---
st.subheader("Forecast")
fig = plot_historical_vs_forecast(df.tail(180), scenario_forecast)
st.plotly_chart(fig, use_container_width=True)

# --- Forecast table + download ---
st.subheader("Forecast Table")
st.dataframe(scenario_forecast, use_container_width=True)

csv_bytes = scenario_forecast.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Forecast CSV", data=csv_bytes,
    file_name=f"forecast_store_{store_id}.csv", mime="text/csv",
)

# --- Business summary ---
st.subheader("Business Summary")
summary = generate_summary(
    scenario_forecast,
    historical_avg=df["Sales"].tail(90).mean(),
    mape=metrics["MAPE"],
    growth_pct=growth_pct,
)
st.markdown(summary)