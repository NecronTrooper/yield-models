import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import prices as P   # noqa: E402


def _csv(tmp_path, n=48, drop=None, with_full_b=False):
    rows = []
    for t in range(n):
        y, m = 2022 + (t + 9) // 12, (t + 9) % 12 + 1
        if with_full_b:
            rows.append(dict(year=y, month=m, region="B", crop_raw="Пшеница", price_kzt_t=50 + t, crop="Пшеница"))
        if drop is not None and t == drop:
            continue
        rows.append(dict(year=y, month=m, region="A", crop_raw="Пшеница", price_kzt_t=100 + t, crop="Пшеница"))
        rows.append(dict(year=y, month=m, region="A", crop_raw="Молоко", price_kzt_t=5.0, crop=np.nan))
    p = tmp_path / "p.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def test_calendar_month():
    assert P.calendar_month(0) == 10
    assert P.calendar_month(3) == 1
    assert P.calendar_month(14) == 12


def test_load_keeps_only_crops_and_fills_one_gap(tmp_path):
    w = P.load_price_series(_csv(tmp_path, drop=20))
    assert list(w.columns) == ["Пшеница|A"] and w.shape[0] == 48
    assert w.attrs["n_filled"] == 1
    assert w.loc[20, "Пшеница|A"] == pytest.approx(120.0)      # линейная интерполяция


def test_load_rejects_gap_at_edge(tmp_path):
    with pytest.raises(ValueError):
        P.load_price_series(_csv(tmp_path, drop=47, with_full_b=True), min_months=40)


def test_simple_forecasts():
    y = np.arange(30, dtype=float)
    assert P.fc_naive(y, 3).tolist() == [29, 29, 29]
    assert P.fc_seasonal_naive(y, 2).tolist() == [18, 19]


def test_ar_ols_recovers_ar1():
    rng = np.random.default_rng(0)
    y = np.zeros(400)
    for i in range(1, 400):
        y[i] = 0.5 + 0.8 * y[i - 1] + rng.normal(0, 0.05)
    f = P.fc_ar_ols(y, 1)
    assert abs(f[0] - (0.5 + 0.8 * y[-1])) < 0.05


def _wide(n=36, k=3, seed=0):
    rng = np.random.default_rng(seed)
    base = 100 + 10 * np.sin(np.arange(n) / 2.0)
    return pd.DataFrame({f"s{j}": base * np.exp(np.cumsum(rng.normal(0, 0.02, n))) for j in range(k)})


def test_backtest_no_leakage():
    """Прогнозы из точки отсчёта t не должны зависеть от значений после t."""
    w = _wide()
    w2 = w.copy()
    w2.iloc[30:] *= 3.0                                   # меняем «будущее» относительно ранних точек отсчёта
    fa = P.backtest(w, horizons=(1, 3), min_train=24, n_seeds=1)
    fb = P.backtest(w2, horizons=(1, 3), min_train=24, n_seeds=1)
    ka = fa[fa["origin_t"] <= 28].set_index(["series", "model", "h", "origin_t"])["y_pred"]
    kb = fb[fb["origin_t"] <= 28].set_index(["series", "model", "h", "origin_t"])["y_pred"]
    np.testing.assert_allclose(ka.sort_index().to_numpy(), kb.loc[ka.index].sort_index().to_numpy(), rtol=1e-8)


def test_backtest_shape_and_targets():
    w = _wide()
    fc = P.backtest(w, horizons=(1, 6), min_train=24, models=["Naive", "AR-OLS"], n_seeds=1)
    assert (fc["target_t"] == fc["origin_t"] + fc["h"]).all()
    assert fc["target_t"].max() == len(w) - 1
    truth = w.stack().rename("v").reset_index()
    assert fc["y_true"].notna().all()
    first = fc[(fc.series == "s0") & (fc.model == "Naive") & (fc.h == 1)].iloc[0]
    assert first["y_true"] == pytest.approx(w.loc[int(first["target_t"]), "s0"])
    assert first["y_pred"] == pytest.approx(w.loc[int(first["origin_t"]), "s0"])
    assert truth.shape[0] == w.size


def test_metrics_and_relative():
    fc = pd.DataFrame(dict(series="a", model=["Naive", "Naive", "X", "X"], h=1, origin_t=[1, 2, 1, 2],
                           target_t=[2, 3, 2, 3], y_true=100.0, y_pred=[110.0, 90.0, 100.0, 100.0]))
    m = P.add_relative_to_naive(P.error_metrics(fc))
    x = m[m.model == "X"].iloc[0]
    assert x["RMSE_kzt"] == 0 and x["rel_RMSE_vs_naive"] == 0
    assert m[m.model == "Naive"].iloc[0]["RMSE_kzt"] == pytest.approx(10.0)


def test_dm_detects_clear_difference_and_handles_zero():
    rng = np.random.default_rng(1)
    d = 0.5 + rng.normal(0, 0.1, 40)
    stat, p, n = P.diebold_mariano_hln(d, 1)
    assert p < 0.001 and n == 40
    assert np.isnan(P.diebold_mariano_hln(np.zeros(20), 3)[1])


# ------------------------------------------------------------ модели из ИПМ: ARIMA, Prophet, LSTM

def test_arima_returns_finite_forecast_of_right_length():
    y = np.log(_wide(36, 1).to_numpy()[:, 0])
    f = P.fc_arima(y, 6)
    assert f.shape == (6,) and np.all(np.isfinite(f))


def test_arima_random_walk_close_to_last_value():
    rng = np.random.default_rng(5)
    y = np.cumsum(rng.normal(0, 0.02, 40)) + 5.0
    f = P.fc_arima(y, 3)
    assert abs(f[0] - y[-1]) < 0.1


def test_prophet_forecast_shape():
    pytest.importorskip("prophet")
    y = np.log(_wide(30, 1).to_numpy()[:, 0])
    f = P.fc_prophet(y, 4)
    assert f.shape == (4,) and np.all(np.isfinite(f))


def test_lstm_forecast_shape_and_determinism():
    pytest.importorskip("torch")
    Y = np.log(_wide(30, 3).to_numpy())
    a = P.fc_lstm_global(Y, [1, 3], n_seeds=1, epochs=5)
    b = P.fc_lstm_global(Y, [1, 3], n_seeds=1, epochs=5)
    assert set(a) == {1, 3} and a[1].shape == (3,)
    np.testing.assert_allclose(a[3], b[3])


def test_backtest_extra_models_no_leakage():
    pytest.importorskip("torch")
    w = _wide()
    w2 = w.copy()
    w2.iloc[30:] *= 3.0
    kw = dict(horizons=(1,), min_train=24, models=["ARIMA", "LSTM"], n_seeds=1)
    fa = P.backtest(w, **kw)
    fb = P.backtest(w2, **kw)
    ka = fa[fa["origin_t"] <= 28].set_index(["series", "model", "h", "origin_t"])["y_pred"].sort_index()
    kb = fb[fb["origin_t"] <= 28].set_index(["series", "model", "h", "origin_t"])["y_pred"].sort_index()
    np.testing.assert_allclose(ka.to_numpy(), kb.loc[ka.index].to_numpy(), rtol=1e-6)


def test_backtest_rejects_unknown_model():
    with pytest.raises(ValueError):
        P.backtest(_wide(), models=["NoSuchModel"])
