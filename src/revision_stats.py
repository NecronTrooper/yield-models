"""
Статистика прогноза «вперёд по времени» по сохранённым предсказаниям (модели не переобучаются).

  python src/revision_stats.py --run wheat_forward_A --out results/rev1_stats/A
  python src/revision_stats.py --exclusions --out results/rev1_stats

Считает: RMSE по годам; разность RMSE (модель минус ориентир «среднее района») с 95% интервалом
бутстрепом лет и блочным бутстрепом (блоки подряд идущих лет, учитывают зависимость соседних лет);
автокорреляцию годовых разностей; тесты Уилкоксона с поправкой Холма на полном наборе лет и после
исключения крайних сезонов.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                          # noqa: E402
from validation_study import ENSEMBLE_NAME, holm            # noqa: E402

BASE = "Baseline: среднее района"
MEMBERS = ["Ridge", "KNN", "SVR", "MLP", "ExtraTrees", "LightGBM", "XGBoost"]
KEYS = ["region", "district_key", "year"]


def load_predictions(run: str) -> pd.DataFrame:
    """Таблица: строки - наблюдения, столбцы - прогнозы моделей, ориентиров и ансамбля."""
    d = pd.read_csv(os.path.join(C.RESULTS_DIR, run, "oof_all.csv"))
    d = d[d.model != "HistGradientBoosting"]
    w = d.pivot_table(index=KEYS + ["y_true"], columns="model", values="y_pred").reset_index()
    assert not w[MEMBERS].isna().any().any(), "не все семь моделей есть в запуске"
    w[ENSEMBLE_NAME] = w[MEMBERS].mean(axis=1)
    return w


def model_columns(w: pd.DataFrame) -> list:
    return [c for c in w.columns if c not in KEYS + ["y_true"]]


def yearly_sse(w: pd.DataFrame):
    models = model_columns(w)
    se = w[models].sub(w.y_true, axis=0) ** 2
    return se.groupby(w.year).sum(), w.groupby("year").size()


def pooled_rmse(sse: pd.DataFrame, n: pd.Series, idx: np.ndarray) -> np.ndarray:
    return np.sqrt(sse.to_numpy()[idx].sum(axis=0) / n.to_numpy()[idx].sum())


def block_indices(n_years: int, block: int, n_boot: int, rng) -> np.ndarray:
    """Круговой блочный бутстреп: годы берутся отрезками длины block (block=1 - обычный бутстреп лет)."""
    n_blocks = int(np.ceil(n_years / block))
    starts = rng.integers(0, n_years, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_years
    return idx.reshape(n_boot, -1)[:, :n_years]


def difference_intervals(w: pd.DataFrame, reference: str = BASE, blocks=(1, 3, 5), n_boot: int = 10000,
                         seed: int = C.SEED) -> pd.DataFrame:
    sse, n = yearly_sse(w)
    models = list(sse.columns)
    ref = models.index(reference)
    point = pooled_rmse(sse, n, np.arange(len(n)))
    rows = []
    for block in blocks:
        rng = np.random.default_rng(seed)
        boots = np.array([pooled_rmse(sse, n, i) for i in block_indices(len(n), block, n_boot, rng)])
        diff = boots - boots[:, [ref]]
        lo, hi = np.quantile(diff, [0.025, 0.975], axis=0)
        for j, m in enumerate(models):
            if m != reference:
                rows.append({"model": m, "reference": reference, "block": block, "rmse": point[j],
                             "rmse_ref": point[ref], "delta": point[j] - point[ref], "lo": lo[j], "hi": hi[j]})
    return pd.DataFrame(rows)


def per_year(w: pd.DataFrame) -> pd.DataFrame:
    sse, n = yearly_sse(w)
    return np.sqrt(sse.div(n, axis=0))


def tests_vs_base(w: pd.DataFrame, drop_years=()) -> pd.DataFrame:
    """Семейство гипотез: все сравнения с «средним района» внутри одной схемы (как в основной работе)."""
    w = w[~w.year.isin(list(drop_years))]
    py = per_year(w)
    sse, n = yearly_sse(w)
    pooled = pd.Series(pooled_rmse(sse, n, np.arange(len(n))), index=sse.columns)
    rows = []
    for m in py.columns:
        if m == BASE:
            continue
        d = py[m] - py[BASE]
        rows.append({"model": m, "rmse": pooled[m], "rmse_base": pooled[BASE], "delta": pooled[m] - pooled[BASE],
                     "years_better": int((d < 0).sum()), "n_years": len(d),
                     "lag1_autocorr": float(d.autocorr(1)), "p": float(wilcoxon(d).pvalue)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.tolist())
    return out


def extreme_scenarios(w: pd.DataFrame) -> dict:
    """Крайние сезоны - по средней урожайности проверочных лет."""
    mean = w.groupby("year").y_true.mean().sort_values()
    low, high = [int(y) for y in mean.index[:2]], [int(y) for y in mean.index[-2:]]
    return {"all years": [], "without 2 poorest": low, "without 2 best": high, "without both": low + high}


def run_stats(run: str, out: str):
    os.makedirs(out, exist_ok=True)
    w = load_predictions(run)
    difference_intervals(w).round(3).to_csv(os.path.join(out, "delta_intervals.csv"), index=False)
    py = per_year(w)
    py.insert(0, "mean_yield", w.groupby("year").y_true.mean())
    py.insert(1, "n", w.groupby("year").size())
    py.round(3).to_csv(os.path.join(out, "per_year_rmse.csv"))
    parts = [tests_vs_base(w, drop).assign(scenario=name, dropped=" ".join(map(str, drop)))
             for name, drop in extreme_scenarios(w).items()]
    pd.concat(parts, ignore_index=True).round(4).to_csv(os.path.join(out, "robustness.csv"), index=False)
    jack = [tests_vs_base(w, [y]).assign(dropped=int(y)) for y in sorted(w.year.unique())]
    jack = pd.concat(jack, ignore_index=True)
    jack.groupby("model").agg(delta_min=("delta", "min"), delta_max=("delta", "max"),
                              p_holm_min=("p_holm", "min"), p_holm_max=("p_holm", "max")
                              ).round(4).to_csv(os.path.join(out, "leave_one_year.csv"))


def exclusions(out: str):
    """Что именно отброшено фильтрами выборки и какие годы есть у каждой административной единицы."""
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(C.DATA_PATH)
    cand = df[(df.is_group == 0) & (df.crop == "Пшеница") & df[C.TARGET].notna()].copy()
    cand["status"] = "kept"
    cand.loc[cand.gs_precip_mm.isna() | cand.lat.isna(), "status"] = "no_climate"
    cand.loc[cand.area_suspect == 1, "status"] = "suspect_area"
    cand.loc[cand.yield_derived == 1, "status"] = "derived_yield"
    t = cand.groupby("status")[C.TARGET].agg(["count", "mean", "std", "median"])
    reg = pd.crosstab(cand.region, cand.status)
    yrs = pd.crosstab(cand.year, cand.status)
    units = cand[cand.status == "kept"].groupby(["region", "district_key"]).year.agg(["min", "max", "count"])
    t.round(1).to_csv(os.path.join(out, "excluded_yield.csv"))
    reg.to_csv(os.path.join(out, "excluded_by_region.csv"))
    yrs.to_csv(os.path.join(out, "excluded_by_year.csv"))
    units.to_csv(os.path.join(out, "unit_coverage.csv"))
    print(t.round(1).to_string())
    print(reg.to_string())
    print(yrs[[c for c in yrs.columns if c != "kept"]].loc[lambda x: x.sum(axis=1) > 0].to_string())
    print("units:", len(units))
    print(units[units["count"] < 35].to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--exclusions", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.exclusions:
        exclusions(a.out)
    if a.run:
        run_stats(a.run, a.out)


if __name__ == "__main__":
    main()
