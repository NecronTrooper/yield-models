"""
Рекомендательный модуль: структура посева района на сезон Y по информации, известной к моменту посева.

Два блока:
  1. Гибридная коллаборативная фильтрация (CF) для ожидаемой урожайности пары «район - культура».
     Матрица «район x культура» хранит относительный индекс урожайности (урожайность района / среднее по районам за те же годы).
     Сходство районов: косинусное по вектору оценок (индексы урожайности и доли культур в посеве, пропуски = 0 после центрирования)
     смешивается (вес ALPHA) с косинусным сходством по содержательным признакам (координаты, почва, климатические нормы).
     Если у района нет ни одной наблюдаемой оценки (холодный старт), работает только content-based часть.
  2. Линейное программирование (LP): доли культур, максимизирующие ожидаемую валовую выручку с гектара
     при ограничениях: площадь фиксирована; доля каждой культуры не выше порога севооборота; изменение площади культуры
     относительно прошлого года не больше DELTA от общей площади.

Ограничения и допущения (пороги севооборота и DELTA - допущения, а не измеренные величины; их влияние проверяется чувствительностью):
  - нет данных о затратах, поэтому целевая функция - валовая выручка (урожайность x цена), а не прибыль;
  - предполагается, что урожайность культуры не зависит от её доли в севообороте района;
  - ожидаемая урожайность - средняя за последние 5 лет района (так сказано в SUMMARY.md: к моменту посева модели не лучше «среднего района»);
  - ожидаемая цена к посеву - последняя известная месячная цена (наивный прогноз, на цене он не хуже других моделей, см. results/prices).
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog

CROPS = ["Пшеница", "Ячмень", "Подсолнечник"]
CROP_EN = {"Пшеница": "wheat", "Ячмень": "barley", "Подсолнечник": "sunflower"}
NATIONAL = "Республика Казахстан"
HIST_WINDOW = 5          # лет для ожидаемой урожайности
MIN_OBS = 3              # минимум наблюдений в окне
CF_WINDOW = 8            # лет для матрицы CF
ALPHA = 0.3              # вес сходства по оценкам в гибриде
K_NEIGHBORS = 5

# Допущения LP (на каждую культуру: максимум доли в посеве)
DEFAULT_CAPS = {"Пшеница": 0.95, "Ячмень": 0.30, "Подсолнечник": 0.20}
DEFAULT_DELTA = 0.10     # максимум смещения доли культуры за один год


# ------------------------------------------------------------------ данные

def load_panel(path: str) -> pd.DataFrame:
    """Строки район-год-культура для трёх культур: известная площадь > 0 (без area_suspect), известная урожайность."""
    d = pd.read_csv(path)
    d = d[(d["is_group"] == 0) & (d["area_suspect"] == 0) & d["crop"].isin(CROPS)].copy()
    d = d[d["area_ha"].notna() & (d["area_ha"] > 0)]
    d["unit"] = d["region"] + "|" + d["district"]
    d = d[d["yield_kgha"].notna() & (d["yield_outlier"] == 0)]
    return d[["year", "region", "district", "unit", "crop", "area_ha", "yield_kgha", "lat", "lon",
              "gs_precip_mm", "gs_t2m_c"] + [c for c in d.columns if c.startswith("soil_") and c.endswith("_0_30")]].reset_index(drop=True)


def load_prices_long(path: str) -> pd.DataFrame:
    m = pd.read_csv(path)
    m = m[m["crop"].isin(CROPS)].copy()
    m["t"] = (m["year"] - 2022) * 12 + m["month"] - 10
    return m[["region", "crop", "year", "month", "t", "price_kzt_t"]]


def price_at_sowing(prices: pd.DataFrame, region: str, crop: str, year: int, last_month: int = 3):
    """Последняя известная к посеву цена (месяц <= last_month года year); при отсутствии - по стране. (цена, источник)"""
    for reg, tag in ((region, "region"), (NATIONAL, "national")):
        s = prices[(prices["region"] == reg) & (prices["crop"] == crop)
                   & ((prices["year"] < year) | ((prices["year"] == year) & (prices["month"] <= last_month)))]
        if len(s):
            return float(s.sort_values("t").iloc[-1]["price_kzt_t"]), tag
    return np.nan, "none"


def price_at_harvest(prices: pd.DataFrame, region: str, crop: str, year: int):
    """Средняя цена августа-октября года year (фактическая цена реализации); при отсутствии - по стране."""
    for reg, tag in ((region, "region"), (NATIONAL, "national")):
        s = prices[(prices["region"] == reg) & (prices["crop"] == crop) & (prices["year"] == year) & prices["month"].isin([8, 9, 10])]
        if len(s):
            return float(s["price_kzt_t"].mean()), tag
    return np.nan, "none"


# ------------------------------------------------------------------ ожидаемая урожайность и CF

def own_expected_yield(panel: pd.DataFrame, unit: str, crop: str, year: int):
    h = panel[(panel["unit"] == unit) & (panel["crop"] == crop) & (panel["year"] < year) & (panel["year"] >= year - HIST_WINDOW)]
    return float(h["yield_kgha"].mean()) if len(h) >= MIN_OBS else np.nan


def crop_level(panel: pd.DataFrame, crop: str, year: int) -> float:
    """Средняя по районам урожайность культуры, усреднённая за HIST_WINDOW прошлых лет."""
    h = panel[(panel["crop"] == crop) & (panel["year"] < year) & (panel["year"] >= year - HIST_WINDOW)]
    return float(h.groupby("year")["yield_kgha"].mean().mean()) if len(h) else np.nan


def rating_matrix(panel: pd.DataFrame, year: int, mask: tuple = None) -> pd.DataFrame:
    """Район x культура: относительный индекс урожайности за [year-CF_WINDOW, year-1]. mask=(unit, crop) скрывает одну пару (холодный старт)."""
    h = panel[(panel["year"] < year) & (panel["year"] >= year - CF_WINDOW)].copy()
    if mask is not None:
        h = h[~((h["unit"] == mask[0]) & (h["crop"] == mask[1]))]
    lvl = h.groupby(["crop", "year"])["yield_kgha"].transform("mean")
    h["idx"] = h["yield_kgha"] / lvl
    g = h.groupby(["unit", "crop"])["idx"].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= MIN_OBS]
    return g.pivot(index="unit", columns="crop", values="mean").reindex(columns=CROPS)


def share_matrix(panel: pd.DataFrame, year: int) -> pd.DataFrame:
    """Район x культура: средняя доля площади трёх культур за [year-CF_WINDOW, year-1] (практика района)."""
    h = panel[(panel["year"] < year) & (panel["year"] >= year - CF_WINDOW)]
    a = h.pivot_table(index=["unit", "year"], columns="crop", values="area_ha", aggfunc="sum").reindex(columns=CROPS).fillna(0)
    sh = a.div(a.sum(axis=1), axis=0)
    return sh.groupby(level="unit").mean()


def content_matrix(panel: pd.DataFrame, year: int) -> pd.DataFrame:
    """Стандартизованные содержательные признаки района: координаты, почва 0-30 см, нормы осадков и температуры вегетации до year."""
    static = panel.groupby("unit")[["lat", "lon"] + [c for c in panel.columns if c.startswith("soil_")]].first()
    h = panel[panel["year"] < year]
    clim = h.groupby("unit")[["gs_precip_mm", "gs_t2m_c"]].mean()
    X = static.join(clim, how="left")
    X = X.fillna(X.median())
    sd = X.std(ddof=0).replace(0, 1)
    return (X - X.mean()) / sd


def _cos(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(B, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (B @ a) / (na * nb)
    return np.nan_to_num(s, nan=0.0)


def cf_expected_yield(panel: pd.DataFrame, unit: str, crop: str, year: int, mask_own: bool = True,
                      alpha: float = ALPHA, k: int = K_NEIGHBORS, cache: dict = None) -> dict:
    """Ожидаемая урожайность (кг/га) пары (район, культура) по коллаборативной фильтрации.

    mask_own=True скрывает собственную историю пары (проверка холодного старта). Возвращает dict(yield, mode, n_neighbors):
    mode = 'hybrid' (есть оценки района по другим культурам), 'content' (холодный старт района) или 'none'.
    """
    key = (year, unit, crop if mask_own else None)
    if cache is not None and key in cache:
        return cache[key]
    # при mask_own пара (район, культура) полностью исключается: из оценок, из долей посева и из среднего по культуре
    pm = panel[~((panel["unit"] == unit) & (panel["crop"] == crop))] if mask_own else panel
    R = rating_matrix(pm, year)
    S = share_matrix(pm, year)
    C = content_matrix(panel, year)                       # координаты, почва и климат не содержат урожайности культуры
    out = dict(yield_kgha=np.nan, mode="none", n_neighbors=0)
    if unit not in C.index or crop not in R.columns:
        return out
    cand = R.index[R[crop].notna() & (R.index != unit)]
    if len(cand) == 0:
        return out
    sim_content = _cos(C.loc[unit].to_numpy(), C.loc[cand].to_numpy())
    rate_cols = [c for c in CROPS if c != crop]

    def rating_vec(u):
        r = (R.loc[u, rate_cols].to_numpy(dtype=float) - 1.0) if u in R.index else np.full(len(rate_cols), np.nan)
        s = S.loc[u].to_numpy(dtype=float) if u in S.index else np.full(len(CROPS), np.nan)
        return np.concatenate([np.nan_to_num(r, nan=0.0), np.nan_to_num(s, nan=0.0)]), int(np.isfinite(r).sum())

    v0, n_obs = rating_vec(unit)
    if n_obs >= 1:
        V = np.vstack([rating_vec(u)[0] for u in cand])
        sim = alpha * _cos(v0, V) + (1 - alpha) * sim_content
        mode = "hybrid"
    else:
        sim, mode = sim_content, "content"
    pos = np.where(sim > 0)[0]
    if len(pos) == 0:
        return out
    top = pos[np.argsort(-sim[pos])[:k]]
    w = sim[top]
    idx_hat = float(np.sum(w * R.loc[cand[top], crop].to_numpy()) / np.sum(w))
    lvl = crop_level(pm, crop, year)
    out = dict(yield_kgha=idx_hat * lvl, mode=mode, n_neighbors=len(top))
    if cache is not None:
        cache[key] = out
    return out


# ------------------------------------------------------------------ LP

def solve_lp(rev_per_ha: dict, prev_share: dict, caps=None, delta: float = DEFAULT_DELTA) -> dict:
    """Доли культур, максимизирующие sum(rev_c * share_c). Культуры без оценки выручки в задачу не входят (доля фиксирована 0).

    Ограничения: сумма долей = 1; 0 <= share_c <= cap_c; |share_c - prev_c| <= delta.
    Если задача неразрешима (прошлогодняя структура вне порогов), пороги расширяются до прошлогодней доли + delta.
    """
    caps = caps or DEFAULT_CAPS
    cs = [c for c in CROPS if np.isfinite(rev_per_ha.get(c, np.nan))]
    if not cs:
        return {}
    r = np.array([rev_per_ha[c] for c in cs])
    prev = np.array([prev_share.get(c, 0.0) for c in cs])
    prev = prev / prev.sum() if prev.sum() > 0 else np.full(len(cs), 1 / len(cs))
    lo = np.maximum(0.0, prev - delta)
    hi = np.minimum(np.array([caps[c] for c in cs]), prev + delta)
    hi = np.maximum(hi, lo)                                 # прошлогодняя доля выше порога: допускаем остаться на месте
    hi = np.where(prev > np.array([caps[c] for c in cs]), np.maximum(hi, prev), hi)
    res = linprog(-r, A_eq=np.ones((1, len(cs))), b_eq=[1.0], bounds=list(zip(lo, hi)), method="highs")
    if res.status != 0:
        return dict(zip(cs, prev))
    return dict(zip(cs, res.x))


def revenue_per_ha(yield_kgha: float, price_kzt_t: float) -> float:
    return yield_kgha / 1000.0 * price_kzt_t
