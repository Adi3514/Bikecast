"""Forecast metrics and a time-based train/test split."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error: sum|error| / sum|actual|.

    Preferred over MAPE here because hourly bike demand is often near zero
    at night, which makes MAPE blow up.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        raise ValueError("WAPE is undefined when all actuals are zero")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def score(y_true, y_pred) -> dict[str, float]:
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "WAPE": wape(y_true, y_pred)}


def time_split(df: pd.DataFrame, test_days: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last `test_days` become the test set. Never shuffle time series."""
    cutoff = df.index.max() - pd.Timedelta(days=test_days)
    return df[df.index <= cutoff], df[df.index > cutoff]
