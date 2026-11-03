"""
Сбор спутниковых признаков: MODIS NDVI/EVI по окну вокруг центра района, только по пашне.

Источник: MODIS Terra MOD13Q1 v061 (250 м, 16-дневные композиты, с 2000 года), маска пашни ESA WorldCover v200
(класс 40, 2021 год, 10 м, доля пашни в пикселе MODIS не ниже CROP_THR). Окно такое же, как для ERA5-Land:
+-0,2 градуса от центра района. Качество: SummaryQA 0 (хорошее) и 1 (допустимое).

Сохраняются сырые значения по композитам (район, дата, NDVI, EVI, число пикселей пашни): агрегирование
по месяцам и горизонтам прогноза выполняется позже, в Python, чтобы не пересобирать данные.

  python src/ndvi_collect.py --project kz-yeld-ndvi --test     # 3 района, 2 года, без записи
  python src/ndvi_collect.py --project kz-yeld-ndvi            # все районы, 2000-2025 -> data/ndvi_districts_raw.csv

Нужна авторизация: .venv\\Scripts\\earthengine authenticate. Результат продолжается после обрыва (годы, уже
записанные в файл, пропускаются). Замороженный снимок датасета этот скрипт не меняет.
"""

import argparse
import os
import sys
import time

import ee
import pandas as pd

import config as C

WINDOW = 0.2                 # градусов от центра района (как для ERA5-Land)
YEARS = list(range(2000, 2026))
MONTHS = ("04-01", "10-01")  # композиты с 1 апреля по 30 сентября
CROP_THR = 0.5               # минимальная доля пашни в пикселе MODIS
WC_CROPLAND = 40             # класс «Cropland» в ESA WorldCover
OUT_PATH = os.path.join(C.ROOT, "data", "ndvi_districts_raw.csv")
COLUMNS = ["region", "district_key", "lat", "lon", "year", "date", "ndvi", "evi", "n_pix"]


def load_units() -> pd.DataFrame:
    """Районы с координатами из замороженного снимка датасета."""
    df = pd.read_csv(C.DATA_PATH, usecols=["region", "district_key", "lat", "lon"])
    u = df.dropna(subset=["lat", "lon"]).drop_duplicates(["region", "district_key"])
    return u.sort_values(["region", "district_key"]).reset_index(drop=True)


def regions_fc(units: pd.DataFrame) -> ee.FeatureCollection:
    """Окна +-WINDOW вокруг центров; в свойствах только номер строки (без кириллицы)."""
    feats = [
        ee.Feature(ee.Geometry.Rectangle([r.lon - WINDOW, r.lat - WINDOW, r.lon + WINDOW, r.lat + WINDOW]), {"idx": int(i)})
        for i, r in units.iterrows()
    ]
    return ee.FeatureCollection(feats)


def cropland_mask() -> ee.Image:
    """1 там, где доля пашни в квадрате 250 x 250 м вокруг центра пикселя MODIS не ниже CROP_THR.

    Доля считается скользящим средним по 10-метровой маске ESA WorldCover (класс «пашня»). Пересчёт слоя в проекцию
    MODIS через reduceResolution + reproject не работает: у WorldCover глобальная область, и Earth Engine
    отвечает «Reprojection output too large».
    """
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    frac = wc.eq(WC_CROPLAND).focalMean(radius=125, kernelType="square", units="meters")
    return frac.gte(CROP_THR)


def year_rows(year: int, regions: ee.FeatureCollection, modis_proj, mask: ee.Image) -> list:
    col = (ee.ImageCollection("MODIS/061/MOD13Q1")
           .filterDate(f"{year}-{MONTHS[0]}", f"{year}-{MONTHS[1]}")
           .select(["NDVI", "EVI", "SummaryQA"]))
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)

    def per_image(img):
        good = img.select("SummaryQA").lte(1)
        vi = img.select(["NDVI", "EVI"]).multiply(0.0001).updateMask(good).updateMask(mask)
        stats = vi.reduceRegions(collection=regions, reducer=reducer, crs=modis_proj, scale=250, tileScale=4)
        date = img.date().format("YYYY-MM-dd")
        return stats.map(lambda f: ee.Feature(None, f.toDictionary().set("date", date)))

    info = col.map(per_image).flatten().getInfo()
    return [f["properties"] for f in info["features"]]


def pick(props: dict, band: str, stat: str):
    """Имя выходного свойства зависит от версии API: NDVI_mean или mean_NDVI и т.п."""
    for k in (f"{band}_{stat}", f"{stat}_{band}"):
        if k in props:
            return props[k]
    return None


def fetch_year(year: int, regions, proj, mask, units: pd.DataFrame, tries: int = 4) -> pd.DataFrame:
    for t in range(tries):
        try:
            rows = year_rows(year, regions, proj, mask)
            break
        except Exception as e:                      # квота, сеть, таймаут сервера
            if t == tries - 1:
                raise
            print(f"  {year}: ошибка {type(e).__name__}, повтор через {10 * (t + 1)} с: {str(e)[:120]}", flush=True)
            time.sleep(10 * (t + 1))
    recs = []
    for p in rows:
        u = units.loc[int(p["idx"])]
        recs.append({
            "region": u.region, "district_key": u.district_key, "lat": u.lat, "lon": u.lon,
            "year": year, "date": p["date"],
            "ndvi": pick(p, "NDVI", "mean"), "evi": pick(p, "EVI", "mean"), "n_pix": pick(p, "NDVI", "count"),
        })
    return pd.DataFrame(recs, columns=COLUMNS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="идентификатор облачного проекта Earth Engine")
    ap.add_argument("--test", action="store_true", help="3 района, 2 года, без записи в файл")
    ap.add_argument("--years", default=None, help="например 2000-2005")
    a = ap.parse_args()
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    ee.Initialize(project=a.project)
    units = load_units()
    years = YEARS
    if a.years:
        lo, hi = (int(x) for x in a.years.split("-"))
        years = list(range(lo, hi + 1))
    if a.test:
        units = units.iloc[[0, len(units) // 2, len(units) - 1]].reset_index(drop=True)
        years = [2010, 2011]
    print(f"районов: {len(units)}, лет: {years[0]}-{years[-1]}", flush=True)

    proj = ee.ImageCollection("MODIS/061/MOD13Q1").first().select("NDVI").projection()
    regions = regions_fc(units)
    mask = cropland_mask()

    done = set()
    if not a.test and os.path.exists(OUT_PATH):
        done = set(pd.read_csv(OUT_PATH, usecols=["year"])["year"].unique())
    for y in years:
        if y in done:
            print(f"{y}: уже есть, пропуск", flush=True)
            continue
        t0 = time.time()
        df = fetch_year(y, regions, proj, mask, units)
        valid = df["ndvi"].notna().mean() if len(df) else 0
        print(f"{y}: {len(df)} строк, доля с NDVI {valid:.2f}, {time.time() - t0:.0f} с", flush=True)
        if a.test:
            print(df.head(8).to_string())
            print(df.groupby("district_key")[["ndvi", "evi", "n_pix"]].agg(["mean", "min", "max"]).round(3).to_string())
            continue
        df.to_csv(OUT_PATH, mode="a", header=not os.path.exists(OUT_PATH), index=False)
    if not a.test:
        print("готово:", OUT_PATH)


if __name__ == "__main__":
    main()
