"""
Прогноз месячных региональных цен производителей (stat.gov.kz, таблица 5 релиза «Индексы цен и цены в сельском хозяйстве»).

Модели (все работают с логарифмом цены, чтобы ошибки разных рядов были сопоставимы):
  Naive          - последнее известное значение;
  SeasonalNaive  - значение того же месяца год назад;
  AR-OLS         - авторегрессия AR(p) по МНК на логарифме цены, p = 1..3 по AIC на обучающем окне;
  Holt-Winters   - аддитивный тренд с затуханием и аддитивная сезонность 12 (statsmodels);
  Holt           - тот же без сезонности (при 24-47 месяцах сезонные параметры оцениваются ненадёжно);
  MLP-on-lags    - ОБЩАЯ для всех рядов небольшая нейросеть на лагах приростов и месяце; прямая модель на каждый горизонт.
Модели из ИПМ магистранта (МГЗЖ-4), добавлены отдельным запуском:
  ARIMA          - ARIMA(p,1,q), p и q от 0 до 2 по AIC на обучающем окне (statsmodels);
  Prophet        - Prophet (тренд + годовая сезонность) по логарифму цены;
  LSTM           - ОБЩАЯ для всех рядов LSTM (12 последних месяцев: прирост, синус и косинус месяца), прямая модель на каждый горизонт (PyTorch).

Проверка: расширяющееся окно (expanding window), минимальное обучающее окно 24 месяца, прогноз на 1, 3, 6 и 12 месяцев вперёд
из каждой доступной точки отсчёта. На момент точки отсчёта t модель видит только значения до t включительно.
"""

import warnings

import numpy as np
import pandas as pd

HORIZONS = (1, 3, 6, 12)
MIN_TRAIN = 24
MODEL_NAMES = ["Naive", "SeasonalNaive", "AR-OLS", "Holt", "Holt-Winters", "MLP-on-lags"]
EXTRA_MODELS = ["ARIMA", "Prophet", "LSTM"]
ALL_MODELS = MODEL_NAMES + EXTRA_MODELS


# ---------------------------------------------------------------- данные

def load_price_series(path: str, min_months: int = 47) -> pd.DataFrame:
    """Широкая таблица: индекс t = 0..47 (0 = октябрь 2022), столбцы - ряды «культура|регион»; только ряды с >= min_months значений.

    Единственные пропуски (не более одного-двух месяцев подряд внутри ряда) заполняются линейной интерполяцией по времени;
    число заполненных значений возвращается в атрибуте attrs['n_filled'].
    """
    m = pd.read_csv(path)
    m = m[m["crop"].notna()].copy()
    m["t"] = (m["year"] - 2022) * 12 + m["month"] - 10
    m["series"] = m["crop"] + "|" + m["region"]
    wide = m.pivot_table(index="t", columns="series", values="price_kzt_t", aggfunc="mean")
    wide = wide.reindex(range(int(wide.index.min()), int(wide.index.max()) + 1))
    keep = [c for c in wide.columns if wide[c].notna().sum() >= min_months]
    wide = wide[keep]
    filled = int(wide.isna().sum().sum())
    for c in wide.columns:
        s = wide[c]
        first, last = s.first_valid_index(), s.last_valid_index()
        if (first, last) != (wide.index.min(), wide.index.max()):
            raise ValueError(f"ряд {c} не покрывает весь период, пропуски по краям не заполняются")
        wide[c] = s.interpolate(limit=2, limit_area="inside")
    if wide.isna().any().any():
        raise ValueError("остались пропуски длиннее двух месяцев")
    wide.attrs["n_filled"] = filled
    return wide


def calendar_month(t: int) -> int:
    """Номер календарного месяца (1..12) для индекса t (0 = октябрь)."""
    return (t + 9) % 12 + 1


# ---------------------------------------------------------------- простые модели

def fc_naive(y: np.ndarray, hmax: int) -> np.ndarray:
    return np.repeat(y[-1], hmax)


def fc_seasonal_naive(y: np.ndarray, hmax: int) -> np.ndarray:
    n = len(y)
    return np.array([y[n - 12 + ((h - 1) % 12)] for h in range(1, hmax + 1)])


def _ar_design(y: np.ndarray, p: int):
    X = np.column_stack([np.ones(len(y) - p)] + [y[p - k - 1: len(y) - k - 1] for k in range(p)])
    return X, y[p:]


def fc_ar_ols(y: np.ndarray, hmax: int, max_p: int = 3) -> np.ndarray:
    """AR(p) по МНК на уровне логарифма; p выбирается по AIC на одной и той же выборке (последние len(y)-max_p точек)."""
    best = None
    ytr = y
    for p in range(1, max_p + 1):
        X, z = _ar_design(ytr[max_p - p:], p)       # одна и та же длина для всех p
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        rss = float(np.sum((z - X @ beta) ** 2))
        n = len(z)
        aic = n * np.log(rss / n + 1e-12) + 2 * (p + 1)
        if best is None or aic < best[0]:
            Xf, zf = _ar_design(ytr, p)
            beta_f, *_ = np.linalg.lstsq(Xf, zf, rcond=None)   # финальная оценка по всей выборке
            best = (aic, p, beta_f)
    _, p, beta = best
    hist = list(y[-p:][::-1])                                 # y_t, y_{t-1}, ...
    out = []
    for _ in range(hmax):
        nxt = beta[0] + float(np.dot(beta[1:], hist[:p]))
        out.append(nxt)
        hist.insert(0, nxt)
    return np.array(out)


def fc_holt(y: np.ndarray, hmax: int, seasonal: bool) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    kw = dict(trend="add", damped_trend=True, initialization_method="estimated")
    if seasonal:
        kw.update(seasonal="add", seasonal_periods=12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ExponentialSmoothing(y, **kw).fit()
        f = np.asarray(res.forecast(hmax), dtype=float)
    if not np.all(np.isfinite(f)):
        return fc_naive(y, hmax)
    return f


# ---------------------------------------------------------------- MLP на лагах (общая модель)

N_LAGS = 6


def _mlp_features(Y: np.ndarray, t: int, h: int) -> np.ndarray:
    """Признаки для точки отсчёта t (по индексу строки в Y), Y: (T, n_series) логарифмы цен.

    Прирост log p_t - log p_{t-1}, ..., N_LAGS лагов; отклонение от среднего за 12 месяцев; синус/косинус месяца целевой даты.
    """
    d = np.diff(Y, axis=0)                                  # d[k] = Y[k+1]-Y[k]
    lags = np.stack([d[t - 1 - k] for k in range(N_LAGS)], axis=1)          # (n_series, N_LAGS)
    dev = (Y[t] - Y[t - 11: t + 1].mean(axis=0))[:, None]
    ang = 2 * np.pi * calendar_month(t + h) / 12
    cal = np.tile([np.sin(ang), np.cos(ang)], (Y.shape[1], 1))
    return np.hstack([lags, dev, cal])


def fc_mlp_global(Y: np.ndarray, hs, n_seeds: int = 5) -> dict:
    """Y: (T, n_series) - история до точки отсчёта включительно. Возвращает {h: array(n_series)} прогнозов log p_{t+h}."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    T = Y.shape[0]
    t_now = T - 1
    out = {}
    for h in hs:
        rows, tgt = [], []
        for t in range(max(N_LAGS, 11), T - h):              # цель Y[t+h] известна к моменту t_now
            rows.append(_mlp_features(Y, t, h))
            tgt.append(Y[t + h] - Y[t])
        if not rows:
            out[h] = Y[-1]
            continue
        X = np.vstack(rows)
        z = np.concatenate(tgt)
        sc = StandardScaler().fit(X)
        Xs = sc.transform(X)
        xq = sc.transform(_mlp_features(Y, t_now, h))
        preds = []
        for s in range(n_seeds):
            m = MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1e-2, max_iter=800, random_state=s,
                             learning_rate_init=5e-3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(Xs, z)
            preds.append(m.predict(xq))
        out[h] = Y[-1] + np.mean(preds, axis=0)
    return out


# ---------------------------------------------------------------- модели из ИПМ: ARIMA, Prophet, LSTM

def fc_arima(y: np.ndarray, hmax: int, max_p: int = 2, max_q: int = 2) -> np.ndarray:
    """ARIMA(p,1,q) на логарифме цены, порядок по AIC на обучающем окне; при сбое всех подгонок - наивный прогноз."""
    from statsmodels.tsa.arima.model import ARIMA
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    res = ARIMA(y, order=(p, 1, q)).fit()
                except Exception:
                    continue
                if np.isfinite(res.aic) and (best is None or res.aic < best[0]):
                    best = (res.aic, res)
        if best is None:
            return fc_naive(y, hmax)
        f = np.asarray(best[1].forecast(hmax), dtype=float)
    return f if np.all(np.isfinite(f)) else fc_naive(y, hmax)


PROPHET_START = "2022-10-01"          # индекс t = 0 - октябрь 2022


def fc_prophet(y: np.ndarray, hmax: int) -> np.ndarray:
    """Prophet: линейный тренд с точками излома по умолчанию и годовая сезонность (порядок Фурье 3); без интервалов (быстрее)."""
    import logging
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    from prophet import Prophet
    ds = pd.date_range(PROPHET_START, periods=len(y), freq="MS")
    df = pd.DataFrame({"ds": ds, "y": y})
    m = Prophet(yearly_seasonality=3, weekly_seasonality=False, daily_seasonality=False, uncertainty_samples=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(df)
        fut = pd.DataFrame({"ds": pd.date_range(ds[-1] + pd.offsets.MonthBegin(1), periods=hmax, freq="MS")})
        f = m.predict(fut)["yhat"].to_numpy(dtype=float)
    return f if np.all(np.isfinite(f)) else fc_naive(y, hmax)


LSTM_LEN = 12


def _lstm_inputs(Y: np.ndarray, t: int) -> np.ndarray:
    """Вход LSTM для точки отсчёта t: (n_series, LSTM_LEN, 3) - прирост, синус и косинус календарного месяца каждого из последних 12 месяцев."""
    d = np.diff(Y, axis=0)                                   # d[k] = Y[k+1]-Y[k]
    seq = np.stack([d[t - LSTM_LEN + k] for k in range(LSTM_LEN)], axis=1)    # (n_series, LSTM_LEN)
    ang = np.array([2 * np.pi * calendar_month(t - LSTM_LEN + 1 + k) / 12 for k in range(LSTM_LEN)])
    cal = np.broadcast_to(np.stack([np.sin(ang), np.cos(ang)], axis=1), (Y.shape[1], LSTM_LEN, 2))
    return np.concatenate([seq[:, :, None], cal], axis=2)


def fc_lstm_global(Y: np.ndarray, hs, n_seeds: int = 3, epochs: int = 150) -> dict:
    """Общая LSTM (1 слой, 16 нейронов) на все ряды; прямая модель на каждый горизонт; усреднение по n_seeds инициализациям."""
    import torch
    torch.set_num_threads(1)
    T = Y.shape[0]
    t_now = T - 1
    out = {}
    for h in hs:
        X, z = [], []
        for t in range(LSTM_LEN, T - h):                       # цель Y[t+h] известна к t_now
            X.append(_lstm_inputs(Y, t))
            z.append(Y[t + h] - Y[t])
        if not X:
            out[h] = Y[-1]
            continue
        X = np.concatenate(X, axis=0).astype(np.float32)
        z = np.concatenate(z).astype(np.float32)
        mu, sd = X[:, :, 0].mean(), X[:, :, 0].std() + 1e-8     # масштабируем только прирост
        zs = z.std() + 1e-8
        Xs = X.copy()
        Xs[:, :, 0] = (Xs[:, :, 0] - mu) / sd
        xq = _lstm_inputs(Y, t_now).astype(np.float32)
        xq[:, :, 0] = (xq[:, :, 0] - mu) / sd
        Xt, zt, xqt = torch.from_numpy(Xs), torch.from_numpy(z / zs), torch.from_numpy(xq)
        preds = []
        for s in range(n_seeds):
            torch.manual_seed(s)
            lstm = torch.nn.LSTM(3, 16, batch_first=True)
            head = torch.nn.Linear(16, 1)
            opt = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()), lr=1e-2, weight_decay=1e-3)
            for _ in range(epochs):
                opt.zero_grad()
                o, _ = lstm(Xt)
                loss = torch.mean((head(o[:, -1, :]).squeeze(-1) - zt) ** 2)
                loss.backward()
                opt.step()
            with torch.no_grad():
                o, _ = lstm(xqt)
                preds.append(head(o[:, -1, :]).squeeze(-1).numpy() * zs)
        out[h] = Y[-1] + np.mean(preds, axis=0)
    return out


# ---------------------------------------------------------------- бэктест

def backtest(wide: pd.DataFrame, horizons=HORIZONS, min_train: int = MIN_TRAIN, models=None, n_seeds: int = 5) -> pd.DataFrame:
    """Возвращает длинную таблицу прогнозов: series, model, h, origin_t, target_t, y_true, y_pred (в тенге за тонну).

    models - подмножество ALL_MODELS (по умолчанию шесть базовых); считаются только запрошенные модели.
    """
    models = list(models or MODEL_NAMES)
    series_models = {
        "Naive": lambda y, hh: fc_naive(y, hh),
        "SeasonalNaive": lambda y, hh: fc_seasonal_naive(y, hh),
        "AR-OLS": lambda y, hh: fc_ar_ols(y, hh),
        "Holt": lambda y, hh: fc_holt(y, hh, seasonal=False),
        "Holt-Winters": lambda y, hh: fc_holt(y, hh, seasonal=True),
        "ARIMA": lambda y, hh: fc_arima(y, hh),
        "Prophet": lambda y, hh: fc_prophet(y, hh),
    }
    global_models = {"MLP-on-lags": fc_mlp_global, "LSTM": fc_lstm_global}
    unknown = [m for m in models if m not in series_models and m not in global_models]
    if unknown:
        raise ValueError(f"неизвестные модели: {unknown}")
    L = np.log(wide.to_numpy(dtype=float))                  # (T, n_series)
    T, n = L.shape
    rows = []
    for t in range(min_train - 1, T - 1):                    # t - индекс последней известной точки
        hist = L[: t + 1]
        hs = [h for h in horizons if t + h <= T - 1]
        if not hs:
            continue
        hh = max(hs)
        preds = {}
        for j, name in enumerate(wide.columns):
            y = hist[:, j]
            for mod in models:
                if mod in series_models:
                    preds[(name, mod)] = series_models[mod](y, hh)
        glob = {mod: global_models[mod](hist, hs, n_seeds=n_seeds) for mod in models if mod in global_models}
        for j, name in enumerate(wide.columns):
            for h in hs:
                truth = float(np.exp(L[t + h, j]))
                for mod in models:
                    lp = glob[mod][h][j] if mod in glob else preds[(name, mod)][h - 1]
                    rows.append((name, mod, h, t, t + h, truth, float(np.exp(lp))))
    return pd.DataFrame(rows, columns=["series", "model", "h", "origin_t", "target_t", "y_true", "y_pred"])


# ---------------------------------------------------------------- метрики и тесты

def error_metrics(fc: pd.DataFrame, by=("model", "h")) -> pd.DataFrame:
    d = fc.copy()
    d["err"] = d["y_pred"] - d["y_true"]
    d["lerr"] = np.log(d["y_pred"]) - np.log(d["y_true"])
    g = d.groupby(list(by))
    out = g.agg(n=("err", "size"),
                RMSE_kzt=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                MAE_kzt=("err", lambda e: float(np.mean(np.abs(e)))),
                RMSE_log=("lerr", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                MAPE_pct=("lerr", lambda e: float(100 * np.mean(np.abs(np.expm1(e))))),
                ).reset_index()
    return out


def add_relative_to_naive(metrics: pd.DataFrame, by=("h",)) -> pd.DataFrame:
    base = metrics[metrics["model"] == "Naive"][list(by) + ["RMSE_log"]].rename(columns={"RMSE_log": "naive_RMSE_log"})
    m = metrics.merge(base, on=list(by), how="left")
    m["rel_RMSE_vs_naive"] = m["RMSE_log"] / m["naive_RMSE_log"]
    return m.drop(columns="naive_RMSE_log")


def diebold_mariano_hln(d: np.ndarray, h: int):
    """Тест Диболда-Мариано с поправкой Харви-Леборна-Ньюболда на ряд разностей потерь d (по точкам отсчёта); дисперсия с весами Бартлетта.

    H0: средняя разность равна нулю. Возвращает (статистика, p двусторонний, n). Стьюдентово распределение с n-1 степенями свободы.
    """
    from scipy import stats
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 5 or np.allclose(d, 0):
        return float("nan"), float("nan"), n
    dbar = d.mean()
    # Оценка долгосрочной дисперсии с весами Бартлетта (неотрицательна всегда; прямоугольное окно давало отрицательные значения).
    gamma = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))) / n
    if var <= 0:
        return float("nan"), float("nan"), n
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(abs(hln), df=n - 1))
    return float(hln), float(p), n


def dm_tests(fc: pd.DataFrame, baseline: str = "Naive") -> pd.DataFrame:
    """Для каждой модели и горизонта: потери (квадрат ошибки в логарифмах) усредняются по рядам в каждой точке отсчёта,
    затем DM-HLN против базовой модели. Усреднение по рядам учитывает, что ошибки разных областей зависимы между собой."""
    d = fc.copy()
    d["loss"] = (np.log(d["y_pred"]) - np.log(d["y_true"])) ** 2
    piv = d.groupby(["model", "h", "origin_t"])["loss"].mean().reset_index()
    rows = []
    for h in sorted(piv["h"].unique()):
        base = piv[(piv["model"] == baseline) & (piv["h"] == h)].set_index("origin_t")["loss"]
        for mod in piv["model"].unique():
            if mod == baseline:
                continue
            cur = piv[(piv["model"] == mod) & (piv["h"] == h)].set_index("origin_t")["loss"]
            idx = base.index.intersection(cur.index)
            stat, p, n = diebold_mariano_hln((cur.loc[idx] - base.loc[idx]).to_numpy(), h)
            rows.append((mod, h, n, float(cur.loc[idx].mean() - base.loc[idx].mean()), stat, p))
    return pd.DataFrame(rows, columns=["model", "h", "n_origins", "mean_loss_diff_vs_naive", "DM_HLN", "p_value"])
