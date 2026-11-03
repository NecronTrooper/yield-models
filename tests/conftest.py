import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import config as C   # noqa: E402
from data import Sample, build_sample, load_dataset   # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    if not os.path.exists(C.DATA_PATH):
        pytest.skip("нет data/master_dataset_districts.csv - запустите sync_data.py")
    return load_dataset()


@pytest.fixture(scope="session")
def wheat_a(dataset):
    return build_sample(dataset, "wheat", "A")


@pytest.fixture()
def tiny_sample():
    """Небольшая синтетическая выборка той же структуры (30 лет x 6 районов), зависимость от осадков и лага."""
    rng = np.random.default_rng(0)
    years = np.repeat(np.arange(1995, 2025), 6)
    districts = np.tile([f"D{i}" for i in range(6)], 30)
    n = len(years)
    X = pd.DataFrame({"gs_precip_mm": rng.normal(250, 50, n), "gs_t2m_c": rng.normal(15, 1.5, n),
                      "yield_kgha_lag1": rng.normal(1000, 300, n), "lat": rng.uniform(50, 54, n)})
    X.loc[rng.choice(n, 15, replace=False), "yield_kgha_lag1"] = np.nan
    y = 600 + 2.0 * X["gs_precip_mm"] - 30 * X["gs_t2m_c"] + 0.3 * X["yield_kgha_lag1"].fillna(1000) + rng.normal(0, 40, n)
    meta = pd.DataFrame({"region": "R", "district_key": districts, "crop": "Пшеница", "year": years})
    return Sample(X=X, y=pd.Series(y), groups=pd.Series(years), meta=meta,
                  numeric=list(X.columns), categorical=[])
