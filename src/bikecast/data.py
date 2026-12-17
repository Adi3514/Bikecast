"""Download and load the UCI Bike Sharing dataset (hourly)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_FILE = DATA_DIR / "hour.csv"


def download(dest: Path = RAW_FILE, url: str = UCI_URL) -> Path:
    """Download hour.csv from UCI if it isn't already on disk."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        dest.write_bytes(zf.read("hour.csv"))
    return dest


def load(path: Path = RAW_FILE) -> pd.DataFrame:
    """Load hourly data with a proper DatetimeIndex and readable column names."""
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.set_index("timestamp").sort_index()
    df = df.rename(
        columns={
            "cnt": "demand",
            "temp": "temp_norm",
            "atemp": "feels_like_norm",
            "hum": "humidity",
            "weathersit": "weather",
            "workingday": "working_day",
        }
    )
    return reindex_hourly(df)


def reindex_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """The raw data skips some hours (zero rentals or outages).

    Reindex to a complete hourly range so lag features line up correctly.
    Missing demand is filled with 0; other columns are forward-filled.
    """
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    missing = len(full) - len(df)
    out = df.reindex(full)
    out["demand"] = out["demand"].fillna(0)
    out = out.ffill()
    out.index.name = "timestamp"
    out.attrs["filled_hours"] = missing
    return out


if __name__ == "__main__":
    path = download()
    data = load(path)
    print(f"Loaded {len(data):,} hourly rows from {data.index.min()} to {data.index.max()}")
    print(f"Filled {data.attrs['filled_hours']} missing hours")
