# Zoho Revenue Forecasting

A Streamlit dashboard that forecasts weekly business revenue, with a backtest that compares eight forecasting methods on the same weeks.

**The data is simulated.** `generate_data.py` creates the customers, invoices and payments, with a structure modelled on Zoho Books. There is no Zoho connection, and no result here describes a real business.

## Demo

[![A short tour: the 3D chart opens, a week is picked, the view turns to face on and the forecast grows to 52 weeks](docs/demo.gif)](docs/demo.mp4)

Select the preview for the [full one-minute video](docs/demo.mp4), which also shows the totals, cash, what-if and drivers views.

## Dashboard

![The dashboard: the forecast total above a 3D chart, with silver bars for past years and blue bars for the forecast](docs/dashboard.png)

The 3D chart shows each past year as a row of bars, with the forecast in front. Drag to turn it, or choose **Face on** to compare the forecast with the year before. On every chart, point, tap or use the arrow keys for exact amounts. Without WebGL, a flat version is shown instead.

The dashboard forecasts 1 to 52 weeks (or 1 to 12 months) ahead and lets you download the forecast as CSV. It has these views:

| View | What it shows | Assumptions |
|---|---|---|
| Forecast | Weekly revenue, with a range up to 26 weeks | See [Limits](#limits) |
| Monthly and quarterly | Actual and forecast totals | A week counts in the month its Monday falls in. Quarters are calendar quarters. Incomplete periods are marked "Partial". No range is given for totals |
| Cash from invoices | Expected cash over 12 weeks from invoices unpaid at the end of the data | Invoices of each age are paid as they were in the past. Future sales are excluded, so the amount falls away after a few weeks |
| What if? | Forecast after losing customers or changing prices | The customers lost are average ones, the change starts in the first forecast week, and price does not affect demand |
| Why did it change? | The change in revenue split into active customers, invoices per customer and average invoice, over 4, 8, 12 or 26 weeks | Compares with the previous period or the same weeks last year. It is arithmetic, not proof of cause |

## Quick start

You need Git and Python. The commands below were checked with Python 3.13 on Windows; macOS and Linux have not been tested by hand.

```bash
git clone https://github.com/SharanSathyanNair/zoho-revenue-forecasting.git
cd zoho-revenue-forecasting
python -m venv venv
```

Activate the environment with `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (macOS, Linux), then:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the address Streamlit prints (usually http://localhost:8501). No training step is needed: the data and backtest results are in the repository, and the chosen model is refitted when the dashboard makes a forecast.

Run all commands from the project folder, because the scripts use relative paths.

## Results

Each method was refitted at many past dates, saw only the weeks known at that date, and forecast the next 26 weeks. The figures are the mean absolute percentage error (MAPE) of a single week's forecast, averaged over 1, 4, 12 and 26 weeks ahead. Lower is better.

| Method | Development (26 forecast dates) | Holdout (14 forecast dates) |
|---|---:|---:|
| **Prophet** | **5.9%** | **4.6%** |
| Same week last year (baseline) | 6.7% | 7.7% |
| Hybrid (trend and season, plus XGBoost correction) | 7.4% | 5.3% |
| Trend and season (ridge regression) | 8.0% | 5.2% |
| XGBoost (original pipeline) | 9.0% | 7.2% |
| ARIMA | 9.5% | 8.4% |
| Last value (baseline) | 10.1% | 9.1% |
| 8-week mean (baseline) | 10.1% | 8.9% |

Prophet was chosen because it had the lowest development error. The holdout was then run once to confirm the choice, not to change it. Prophet is not the best at every distance: on development, "same week last year" had lower error at 12 and 26 weeks; on holdout, three other models had lower error at 1 week.

Per-distance figures are in [`outputs/backtest_metrics.csv`](outputs/backtest_metrics.csv), and the choice is recorded in [`outputs/model_selection.json`](outputs/model_selection.json).

## Limits

- **The data is simulated** and has a regular yearly pattern, which suits Prophet. Real revenue may behave very differently.
- **The holdout is not fully unseen.** Its weeks were partly looked at in an earlier benchmark.
- **The candidate list was widened** to all the models after the development results were seen, but before the holdout was run.
- **Forecast dates overlap**, so there is much less independent evidence than the number of forecasts suggests.
- **The range is meant to hold 80% of outcomes, but its coverage is uneven.** Ranges measured on development held 95% of holdout forecasts overall, but only 71% (10 of 14) at one week ahead. The dashboard's ranges are then measured on more forecasts, including the holdout ones.
- **Recent check:** 3 of the last 8 weeks fell outside the one-week range.
- **No range past 26 weeks.** Later weeks have not been backtested.
- **Early forecast dates have under two years of history**, so the yearly pattern is weakly identified there.
- The XGBoost settings used in the comparison were tuned on weeks later than most forecast dates, which favours XGBoost.

## Rerun the backtest

```bash
python backtest.py                  # development comparison of all eight methods
python backtest.py --models prophet # selected methods only; saves nothing
```

The holdout step, `python backtest.py --final`, has been run once and refuses to run again. While that record is in `model_selection.json`, `python backtest.py` prints the development results but saves nothing.

To forecast from the command line (26 weeks, written to `outputs/future_forecast.csv`):

```bash
python forecast_engine.py
```

## Rerun the data and XGBoost pipeline

This is optional; the dashboard does not need it. **These scripts overwrite files in `data/`, `models/` and `outputs/`**, so run them on a copy or a new branch.

```bash
python generate_data.py           # simulated customers, invoices, payments
python aggregate.py               # weekly metrics
python feature_engineering.py     # 38 model features
python xgboost_tuning.py          # XGBoost hyperparameter search
python train_xgboost.py           # training, evaluation and SHAP plots
python walk_forward_validation.py # walk-forward check of XGBoost
python prophet_model.py           # standalone Prophet comparison
python arima_model.py             # standalone ARIMA comparison
```

Regenerated company names may differ from the ones in the repository. Tuning replaces `models/best_xgb_params.json`, which changes the XGBoost backtest figures.

### About the original XGBoost model

The project started as an XGBoost forecaster, and that pipeline is kept as a comparison. Its earlier "about 10% test error" was for forecasting **one week ahead**, not many weeks ahead.

A leak of future information in the customer counts has since been corrected in the data. **The saved XGBoost model and plots in `models/` and `outputs/` were made before this fix and have not been regenerated.**

## Tests

```bash
pip install pytest
python -m pytest
```

A GitHub Actions workflow (`.github/workflows/ci.yml`) runs the tests on Ubuntu and Windows.

## Project structure

```text
app.py, components.py, utils.py   dashboard
frontend/                         charts, styles, font and Three.js
.streamlit/config.toml            dashboard theme
business_views.py, cash_flow.py   totals, what-if, drivers, cash
forecast_engine.py                forecasts and ranges
revenue_model.py                  Prophet, trend and season, hybrid
backtest.py                       model comparison and selection

generate_data.py, aggregate.py    simulated data and weekly metrics
feature_engineering.py            XGBoost features
xgboost_tuning.py, train_xgboost.py, walk_forward_validation.py,
prediction_interval.py            original XGBoost pipeline
prophet_model.py, arima_model.py  comparison models

data/  models/  outputs/  tests/  .github/
```

Built with Python, pandas, NumPy, Prophet, XGBoost, scikit-learn, pmdarima, SHAP, Streamlit and Three.js. Three.js (MIT) and the Anek Latin font (OFL) are included in `frontend/vendor/` with their licences.

## Possible next steps

These are ideas, not features: a direct Zoho Books API connection, automatic retraining, multi-company forecasting and cloud deployment.

## Author

**Sharan Sathyan Nair**

Business revenue forecasting, modelled on Zoho Books data.
