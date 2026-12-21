import numpy as np
import pytest

from bikecast.evaluate import mae, rmse, score, time_split, wape


def test_metrics_basic():
    y, p = [10, 20, 30], [12, 18, 30]
    assert mae(y, p) == pytest.approx(4 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt(8 / 3))
    assert wape(y, p) == pytest.approx(4 / 60)
    assert set(score(y, p)) == {"MAE", "RMSE", "WAPE"}


def test_wape_all_zero_raises():
    with pytest.raises(ValueError):
        wape([0, 0], [1, 1])


def test_time_split_has_no_overlap(hourly):
    train, test = time_split(hourly, test_days=14)
    assert train.index.max() < test.index.min()
    assert len(train) + len(test) == len(hourly)
