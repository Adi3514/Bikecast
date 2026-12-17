import pandas as pd

from bikecast.data import reindex_hourly


def test_reindex_fills_gaps():
    idx = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 04:00"])
    df = pd.DataFrame({"demand": [5.0, 6.0, 7.0], "temp_norm": [0.1, 0.2, 0.3]}, index=idx)
    out = reindex_hourly(df)
    assert len(out) == 5
    assert out.attrs["filled_hours"] == 2
    assert out.loc["2024-01-01 02:00", "demand"] == 0
    assert out.loc["2024-01-01 02:00", "temp_norm"] == 0.2
