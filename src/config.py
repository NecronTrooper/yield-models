"""
Конфигурация экспериментов: пути, фиксированные параметры, наборы признаков.

Граница проекта: этот каталог (yield_models) не импортирует и не запускает парсер данных.
Единственная точка входа данных - замороженная копия датасета data/master_dataset_districts.csv
(создаётся sync_data.py вместе с хешем в data/SNAPSHOT.md).
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "master_dataset_districts.csv")
RESULTS_DIR = os.path.join(ROOT, "results")

SEED = 42
N_OUTER_FOLDS = 10          # требование задания: k = 10
TARGET = "yield_kgha"
GROUP_COL = "year"

CROP_SCOPES = {
    "wheat": ["Пшеница"],
    "three": ["Пшеница", "Ячмень", "Подсолнечник"],
}

# --- Фильтры выборки (см. docs/Описание_датасета_и_моделей.docx, раздел 2.5) ---
# is_group == 0, yield_derived == 0, area_suspect == 0, урожайность известна, есть климат и координаты.

# --- Признаки ---
CLIMATE = [
    "gs_t2m_c", "gs_precip_mm", "gs_pot_evap_mm", "gs_solar_mjm2",
    "mayjul_precip_mm", "mayjul_t2m_c", "junaug_t2m_c", "junaug_pot_evap_mm",
    "winter_t2m_c", "may_soil_water_l1", "may_soil_water_l2", "jun_soil_water_l1",
    "jul_soil_water_l1", "jul_soil_water_l2", "jun_precip_mm", "jul_precip_mm",
    "gs_gdd5", "coldseason_precip_mm", "aridity_index", "mayjul_aridity", "water_balance_mm",
]
SOIL = [f"soil_{p}_{d}" for p in ("bdod", "cec", "clay", "nitrogen", "phh2o", "sand", "silt", "soc")
        for d in ("0_30", "30_60")]
LAGS = [
    "yield_kgha_lag1", "yield_kgha_lag2", "yield_kgha_lag3", "yield_kgha_roll3", "yield_kgha_roll5",
    "yield_rel_region_lag1", "region_crop_yield_lag1",
]
COORDS = ["lat", "lon"]
# Погода вегетации, которая неизвестна на момент посева: исключается из набора B
KNOWN_AT_SOWING_CLIMATE = ["winter_t2m_c", "coldseason_precip_mm"]

FEATURE_SETS = {
    "A": CLIMATE + SOIL + LAGS + COORDS,                               # ретроспективная модель (46)
    "B": KNOWN_AT_SOWING_CLIMATE + SOIL + LAGS + COORDS,               # модель на момент посева (27)
}

# Блоки признаков для абляции: набор можно задать строкой вида "climate+soil+coords"
BLOCKS = {"climate": CLIMATE, "soil": SOIL, "lags": LAGS, "coords": COORDS}

# Столбцы, которые НЕЛЬЗЯ использовать как признаки: связаны с целью напрямую или содержат ошибки единиц
FORBIDDEN_FEATURES = ["production_ton", "area_ha", "area_ha_lag1", "yield_kgha",
                      "is_group", "is_city", "yield_derived", "area_suspect", "yield_outlier", "pet_suspect"]

CATEGORICAL = ["crop"]      # добавляется как индикаторы только если в выборке больше одной культуры
