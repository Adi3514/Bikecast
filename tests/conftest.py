import pandas as pd
import pytest


@pytest.fixture
def hourly():
    """12 weeks of synthetic hourly data with a perfectly weekly pattern."""
    idx = pd.date_range("2024-01-01", periods=24 * 7 * 12, freq="h")
    demand = 10 * idx.hour + idx.day_of_week
    return pd.DataFrame({"demand": demand.astype(float)}, index=idx)
