# BikeCast: Hourly Bike-Share Demand Forecasting

Forecasts hourly bike rental demand for Washington D.C.'s Capital Bikeshare system and serves predictions through an API.

> **Status:** Week 1 of 4 in progress.

## Problem

Bike-share operators need to know how many bikes will be rented each hour, so they can rebalance stations before shortages happen. This project predicts demand up to 7 days ahead.

## Data

[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset): 17,379 hourly records (2011–2012) with weather, season and holiday flags. Hours missing from the raw file are filled as zero demand so lag features stay aligned.

## Results

Test set: last 60 days of 2012. Lower is better. WAPE is used instead of MAPE because night-time demand is near zero.

| Model | MAE | RMSE | WAPE |
| --- | --- | --- | --- |
| Seasonal naive (same hour last week) | _run to fill_ | | |
| Hour-of-week mean (last 8 weeks) | | | |
| _LightGBM (Week 2)_ | | | |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install

python -m bikecast.data           # downloads data/hour.csv
python -m bikecast.run_baselines  # prints the results table
pytest -q
```

## Project structure

```
src/bikecast/
  data.py           download + clean hourly data
  evaluate.py       metrics (MAE, RMSE, WAPE) and time-based split
  baselines.py      seasonal naive + hour-of-week mean
  run_baselines.py  Week 1 entry point
tests/              unit tests on synthetic data (no downloads in CI)
notebooks/          EDA
```

## Roadmap

- [ ] Week 1: data pipeline, baselines, tests, CI
- [ ] Week 2: feature engineering, LightGBM, Prophet, rolling-origin CV, MLflow
- [ ] Week 3: FastAPI endpoint, Docker, deployment, dashboard
- [ ] Week 4: scheduled retraining, drift monitoring
