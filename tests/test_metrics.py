import pytest

from metrics import regression_metrics


def test_known_values():
    m = regression_metrics([1, 2, 3, 4], [1, 2, 3, 5])
    assert m["rmse"] == pytest.approx(0.5)
    assert m["mae"] == pytest.approx(0.25)
    assert m["r2"] == pytest.approx(1 - 1 / 5)


def test_perfect_prediction():
    m = regression_metrics([5, 6, 7], [5, 6, 7])
    assert m["rmse"] == 0 and m["r2"] == 1
