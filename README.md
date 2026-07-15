<h1 align="center">Sales Forecasting Dashboard</h1>

<p align="center">
  An interactive forecasting dashboard that predicts short-term store demand and
  separates <strong>data-driven forecasts</strong> from <strong>business what-if
  scenarios</strong> — so Operations teams can plan inventory with both grounded
  predictions and their own growth assumptions.
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://pandas.pydata.org/"><img src="https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white" alt="pandas" /></a>
  <a href="https://facebook.github.io/prophet/"><img src="https://img.shields.io/badge/Prophet-forecasting-0467DF?style=flat" alt="Prophet" /></a>
  <a href="https://www.statsmodels.org/"><img src="https://img.shields.io/badge/statsmodels-Holt--Winters-8A2BE2?style=flat" alt="statsmodels" /></a>
  <a href="https://plotly.com/"><img src="https://img.shields.io/badge/Plotly-interactive%20charts-3F4F75?style=flat&logo=plotly&logoColor=white" alt="Plotly" /></a>
</p>

---

## Screenshots

| | |
|---|---|
| ![Empty state — upload prompt](assets/1.png) | ![Data preview and model accuracy](assets/2.png) |
| *Landing state: upload a CSV to begin* | *Cleaned data preview + held-out test accuracy* |
| ![Forecast chart](assets/3.png) | ![Forecast with confidence interval](assets/4.png) |
| *Historical vs. forecast (Seasonal Naive)* | *Prophet forecast with confidence interval band* |

![Forecast table and business summary](assets/5.png)
*Downloadable forecast table + plain-English business summary*

## Overview

Retail Operations teams need to answer a recurring question: *how much should we stock
over the next few weeks?* This dashboard forecasts short-term demand from historical
sales data, benchmarks multiple forecasting approaches against each other, and layers a
business-controlled growth scenario on top — while keeping the model's prediction and
the business's assumption **visually and numerically separate**, so no one mistakes an
assumption for a data-driven fact.

## Business Problem

Given a store's historical daily sales, forecast demand over a configurable horizon
(1–12 weeks) with enough accuracy to inform inventory decisions, and communicate that
forecast in language an Operations Manager — not a data scientist — can act on.

## Dataset

[Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales) (Kaggle)
— ~1M daily records across 1,115 stores, including promotions, state/school holidays,
and store closures. Download `train.csv` and place it in `data/` (not committed to git;
see `.gitignore`).

## Approach

- **Cleaning** — datetime parsing, holiday-category normalization, closed-day filtering
  (closed days have zero sales by definition and would bias seasonality detection if left in)
- **Chronological train/test split** — never randomly shuffled; time series leakage would
  silently inflate offline accuracy while failing in production
- **Model comparison** — Seasonal Naive (baseline) vs Holt-Winters (trend/seasonal
  decomposition) vs Prophet (Bayesian curve fitting with native confidence intervals),
  evaluated with **MAE / RMSE / MAPE** on a held-out recent window
- **Extensible model registry** — new models (SARIMA, XGBoost) register in
  `models/model_factory.py` without touching the dashboard UI
- **Scenario analysis** — a growth/decline slider applied strictly *after* the model
  forecast, keeping "what the model predicts" and "what the business assumes" auditable
  as separate numbers
- **Business storytelling** — auto-generated plain-English summaries translating model
  output into stocking recommendations

## Results

Evaluated on Store 1, held-out test window of the most recent ~42 days, 30-day forecast horizon:

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal Naive (baseline) | 751 | 902 | 17.5% |
| Holt-Winters | 670 | 781 | 14.9% |
| Prophet | **665** | **762** | 15.5% |

**Headline model: Prophet.** It edges out Holt-Winters on raw-unit error (MAE/RMSE) and is
close enough on MAPE (15.5% vs 14.9%) that the two are effectively tied — but Prophet is the
only model that natively outputs a confidence interval, which is what powers the shaded
uncertainty band in the dashboard's chart and gives the business summary something more
honest to say than a single bare number.

## Key findings

- Both real models comfortably beat the naive baseline (17.5% → ~15% MAPE), confirming the
  weekly seasonality Seasonal Naive already captures is the dominant signal — but modeling
  trend/level explicitly on top of it still earns a meaningful accuracy gain.
- Holt-Winters and Prophet are close enough on accuracy alone that the deciding factor was
  Prophet's native confidence interval, not raw error — a reminder that "best model" isn't
  only about the lowest error number.
- Holiday and promo flags create sharp, short-lived spikes that a purely trend/seasonal
  model can systematically under-forecast — worth flagging as a known limitation.
- Forecast uncertainty (Prophet's confidence interval) widens meaningfully beyond a
  ~4-week horizon — a useful caveat for the "Recommendation" text shown to Operations.

## Dashboard features

- CSV upload with automatic datetime detection and data preview
- Missing-value and data-quality checks surfaced before forecasting
- Model selector (Seasonal Naive / Holt-Winters / Prophet), forecast horizon slider
- Historical vs. forecast chart with confidence interval (Prophet)
- Forecast table with CSV download
- Held-out test accuracy metrics (MAE, RMSE, MAPE)
- Business scenario slider, kept mathematically separate from the model's own prediction
- Auto-generated plain-English business summary and recommendation

## Project structure

```text
sales_forecasting_dashboard/
├── app.py                  # Streamlit entry point — UI wiring only
├── requirements.txt
├── README.md
├── data/                   # raw CSVs (gitignored)
├── models/
│   ├── seasonal_naive.py
│   ├── holt_winters.py
│   ├── prophet_model.py
│   └── model_factory.py    # extensibility registry
├── utils/
│   ├── data_loader.py
│   ├── clean_data.py
│   ├── split.py
│   ├── metrics.py
│   ├── scenario.py
│   ├── business_summary.py
│   ├── charts.py
│   └── eda.py
├── notebooks/
│   └── first.ipynb         # exploratory analysis, model comparison
├── pages/                  # reserved for future multi-page Streamlit views (unused so far)
├── forecasts/              # reserved for cached forecast exports (unused — downloads stream directly to the browser)
└── assets/                 # logos/screenshots for this README (unused so far)
```

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows: venv\Scripts\activate | Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

Recommended path for a portfolio project: **Streamlit Community Cloud** — free, connects
directly to a GitHub repo, and redeploys automatically on push. Steps:

1. Push this repo to GitHub (with `data/` gitignored — Streamlit Cloud users upload their
   own CSV via the app's file uploader).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub account,
   and point it at `app.py`.
3. Confirm `requirements.txt` is at the repo root — Streamlit Cloud installs from it
   automatically.

Alternatives: **Render** or **Railway** if you want a persistent backend or plan to add a
FastAPI service alongside the dashboard later — both support Docker deploys, which
Streamlit Community Cloud does not.

## Future improvements

- Add SARIMA and XGBoost to the model registry for direct comparison against Prophet
- Multi-store comparison view (currently single-store per session)
- Incorporate `Promo` and `StateHoliday` as regressors in Prophet (`add_regressor`)
- Walk-forward (rolling-origin) cross-validation instead of a single train/test split,
  for a more robust accuracy estimate
- Dockerize for Render/Railway deployment alongside the Streamlit Cloud option

---

<p align="center"><sub>Built as part of a hands-on data science portfolio.</sub></p>