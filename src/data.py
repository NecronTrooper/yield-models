"""Загрузка датасета, отбор строк и сборка матрицы признаков."""

from dataclasses import dataclass

import pandas as pd

import config as C


@dataclass
class Sample:
    X: pd.DataFrame          # признаки (включая crop, если культур больше одной)
    y: pd.Series
    groups: pd.Series        # год - для разбиения по годам
    meta: pd.DataFrame       # region, district_key, crop, year - для базовых моделей и анализа ошибок
    numeric: list
    categorical: list


def load_dataset(path: str = C.DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def select_rows(df: pd.DataFrame, crops: list) -> pd.DataFrame:
    """Строки, пригодные для обучения (правила - раздел 2.5 описания датасета)."""
    m = df[
        (df["is_group"] == 0)
        & df["crop"].isin(crops)
        & df[C.TARGET].notna()
        & (df["yield_derived"] == 0)
        & (df["area_suspect"] == 0)
        & df["gs_precip_mm"].notna()
        & df["lat"].notna()
    ]
    return m.sort_values(["region", "district_key", "crop", "year"]).reset_index(drop=True)


def resolve_features(spec: str) -> list:
    """'A' / 'B' или список блоков через '+', например 'climate+soil+coords'."""
    if spec in C.FEATURE_SETS:
        return list(C.FEATURE_SETS[spec])
    parts = spec.split("+")
    unknown = [p for p in parts if p not in C.BLOCKS]
    if unknown:
        raise ValueError(f"неизвестные блоки признаков: {unknown}; доступны {list(C.BLOCKS)} и наборы {list(C.FEATURE_SETS)}")
    cols = []
    for p in parts:
        cols += [c for c in C.BLOCKS[p] if c not in cols]
    return cols


def block_of(feature: str) -> str:
    """К какому блоку относится признак (для групповой важности)."""
    for name, cols in C.BLOCKS.items():
        if feature in cols:
            return name
    return "crop" if feature == "crop" else "other"


def build_sample(df: pd.DataFrame, scope: str = "wheat", feature_set: str = "A") -> Sample:
    crops = C.CROP_SCOPES[scope]
    rows = select_rows(df, crops)
    numeric = resolve_features(feature_set)
    bad = [c for c in numeric if c in C.FORBIDDEN_FEATURES]
    if bad:
        raise ValueError(f"запрещённые признаки в наборе {feature_set}: {bad}")
    categorical = list(C.CATEGORICAL) if len(crops) > 1 else []
    X = rows[numeric + categorical].copy()
    return Sample(
        X=X,
        y=rows[C.TARGET].astype(float),
        groups=rows[C.GROUP_COL].astype(int),
        meta=rows[["region", "district_key", "crop", "year"]].copy(),
        numeric=numeric,
        categorical=categorical,
    )
