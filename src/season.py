"""
Признаки для внутрисезонных прогнозов: погода и спутник, известные к дате прогноза.

Горизонты: 1 июня, 1 июля, 1 августа. К дате прогноза доступны:
  - месячная погода ERA5-Land за полные месяцы до даты (к 1 июня - до мая включительно, и т. д.);
  - зимние признаки (декабрь-февраль, холодный период октябрь-март);
  - 16-дневные композиты MODIS, которые закончились не позже даты (дата композита + 16 дней <= дата прогноза).
"""

import os

import numpy as np
import pandas as pd

import config as C

MONTHLY_PATH = os.path.join(C.ROOT, "data", "era5_districts_monthly.csv")
NDVI_PATH = os.path.join(C.ROOT, "data", "ndvi_districts_raw.csv")
KEY = ["region", "district_key", "year"]
VARS = ["t2m_c", "precip_mm", "pot_evap_mm", "soil_water_l1", "soil_water_l2", "solar_mjm2"]

# горизонт -> (последний полный месяц погоды, месяц и день даты прогноза)
HORIZONS = {"jun1": (5, (6, 1)), "jul1": (6, (7, 1)), "jul15": (6, (7, 15)),
            "aug1": (7, (8, 1)), "aug15": (7, (8, 15))}   # погода месячная: 15 июля и 15 августа - те же месяцы, что 1 июля и 1 августа
LAGS_COORDS = C.LAGS + C.COORDS


def weather_features(horizon: str, path: str = MONTHLY_PATH) -> pd.DataFrame:
    """Погода, известная к дате прогноза: месяцы апрель - последний полный месяц и зимние признаки."""
    last_month = HORIZONS[horizon][0]
    m = pd.read_csv(path)
    wide = m.pivot_table(index=KEY, columns="month", values=VARS)
    wide.columns = [f"{v}_m{int(mm):02d}" for v, mm in wide.columns]
    wide = wide.reset_index()
    out = wide[KEY].copy()
    for mm in range(4, last_month + 1):
        for v in VARS:
            out[f"{v}_m{mm:02d}"] = wide[f"{v}_m{mm:02d}"]
    prev = wide[KEY].copy()
    prev["year"] = prev["year"] + 1                         # данные года Y-1 присоединяются к году Y
    for v in ("t2m_c", "precip_mm"):
        for mm in (10, 11, 12):
            prev[f"prev_{v}_m{mm:02d}"] = wide[f"{v}_m{mm:02d}"]
    prev = prev[KEY + [c for c in prev.columns if c.startswith("prev_")]]
    out = out.merge(prev, on=KEY, how="left")
    out["winter_t2m"] = out[["prev_t2m_c_m12"]].join(wide[["t2m_c_m01", "t2m_c_m02"]]).mean(axis=1)
    out["coldseason_precip"] = (out[[f"prev_precip_mm_m{mm}" for mm in (10, 11, 12)]].sum(axis=1, min_count=3)
                                + wide[[f"precip_mm_m{mm:02d}" for mm in (1, 2, 3)]].sum(axis=1, min_count=3))
    out = out.drop(columns=[c for c in out.columns if c.startswith("prev_")])
    # компактная погода: суммы и средние с апреля до последнего полного месяца (9 признаков вместо 20-35 месячных)
    months = range(4, last_month + 1)
    def cols(v):
        return [f"{v}_m{mm:02d}" for mm in months]
    out["c_precip_sum"] = out[cols("precip_mm")].sum(axis=1)
    out["c_pet_sum"] = out[cols("pot_evap_mm")].sum(axis=1)
    out["c_t2m_mean"] = out[cols("t2m_c")].mean(axis=1)
    out["c_solar_sum"] = out[cols("solar_mjm2")].sum(axis=1)
    out["c_water_bal"] = out["c_precip_sum"] - out["c_pet_sum"]
    out["c_sw1_last"] = out[f"soil_water_l1_m{last_month:02d}"]
    out["c_sw2_last"] = out[f"soil_water_l2_m{last_month:02d}"]
    return out


def ndvi_features(horizon: str, path: str = NDVI_PATH) -> pd.DataFrame:
    """NDVI и EVI по композитам, закончившимся к дате прогноза: последний, максимум, среднее, сумма."""
    mo, day = HORIZONS[horizon][1]
    raw = pd.read_csv(path, parse_dates=["date"])
    raw["end"] = raw["date"] + pd.Timedelta(days=16)
    raw = raw[raw["end"] <= pd.to_datetime(raw["year"].astype(str) + f"-{mo:02d}-{day:02d}")]
    raw = raw.sort_values(KEY + ["date"])
    g = raw.groupby(KEY)
    out = g.agg(ndvi_last=("ndvi", "last"), ndvi_max=("ndvi", "max"), ndvi_mean=("ndvi", "mean"), ndvi_sum=("ndvi", "sum"),
                evi_last=("evi", "last"), evi_max=("evi", "max"), evi_mean=("evi", "mean"), n_comp=("ndvi", "size")).reset_index()
    return out


def build_frame(horizon: str, crops=None) -> pd.DataFrame:
    """Строки выборки (пшеница, 2000-2025, без районов без пашни в окне) с погодой и NDVI к дате прогноза."""
    from data import load_dataset, select_rows
    crops = crops or C.CROP_SCOPES["wheat"]
    s = select_rows(load_dataset(), crops)
    s = s[s["year"] >= 2000]
    w = weather_features(horizon)
    n = ndvi_features(horizon)
    f = s.merge(w, on=KEY, how="left").merge(n, on=KEY, how="left")
    ok = f["ndvi_last"].notna()
    return f[ok].reset_index(drop=True)


def feature_sets(horizon: str, frame: pd.DataFrame) -> dict:
    weather = [c for c in frame.columns if any(c.startswith(v + "_m") for v in VARS)] + ["winter_t2m", "coldseason_precip"]
    compact = [c for c in frame.columns if c.startswith("c_")] + ["winter_t2m", "coldseason_precip"]
    ndvi = ["ndvi_last", "ndvi_max", "ndvi_mean", "ndvi_sum", "evi_last", "evi_max", "evi_mean"]
    base = list(LAGS_COORDS)
    return {"L": base, "W": weather + base, "Wc": compact + base, "N": ndvi + base,
            "WN": weather + ndvi + base, "WcN": compact + ndvi + base}
