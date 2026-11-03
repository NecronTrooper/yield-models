"""
Сводка внутрисезонных экспериментов (results/season): RMSE по горизонтам и наборам признаков, парные тесты.

Для каждой схемы (loyo_purged, forward) и горизонта (jun1, jul1, jul15, aug1) собираются предсказания вне обучения
наборов L, Wc, N, WcN; к семи моделям добавляется ансамбль (равновесное среднее, веса не подбираются).

Основные (заранее заданные) проверки считаются по ансамблю: каждый набор против ориентира «среднее района» и три
сравнения наборов (N против Wc, WcN против Wc, WcN против N). Парный критерий Уилкоксона по годам, поправка Холма
отдельно для каждой схемы. Для Extra Trees и Ridge те же сравнения приводятся справочно (в семейство поправки не входят).

  python src/season_report.py        ->  results/season/report/{summary,tests}_<схема>.csv и печать таблиц
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                                      # noqa: E402
from metrics import regression_metrics                                  # noqa: E402
from validation_study import ENSEMBLE_NAME, add_ensemble, holm, per_year_rmse   # noqa: E402

ROOT = os.path.join(C.RESULTS_DIR, "season")
OUT = os.path.join(ROOT, "report")
MODELS = ["Ridge", "KNN", "SVR", "MLP", "ExtraTrees", "XGBoost", "LightGBM"]
HORIZONS = ["jun1", "jul1", "jul15", "aug1"]
WEATHER_HORIZON = {"jun1": "jun1", "jul1": "jul1", "jul15": "jul1", "aug1": "aug1"}   # погода месячная
SCHEMES = ["loyo_purged", "forward"]
BASE = "Baseline: среднее района"
SENSITIVITY = ["ExtraTrees", "Ridge"]


def set_dirs(h: str) -> dict:
    return {"L": "jul1_L", "Wc": f"{WEATHER_HORIZON[h]}_Wc", "N": f"{h}_N", "WcN": f"{h}_WcN"}


def load_set(dirname: str, scheme: str):
    """Предсказания набора в схеме (с ансамблем) или None, если не все модели посчитаны."""
    parts = os.path.join(ROOT, dirname, "parts")
    need = [os.path.join(parts, f"{scheme}__{m}_oof.csv") for m in MODELS] + [os.path.join(parts, f"{scheme}__baselines_oof.csv")]
    if not all(os.path.exists(p) for p in need):
        return None
    oof = pd.concat([pd.read_csv(p) for p in need], ignore_index=True)
    return add_ensemble(oof, MODELS)


def yearly(oof: pd.DataFrame, model: str) -> pd.Series:
    return per_year_rmse(oof[oof.model == model].assign(model=model))[model]


def paired(a: pd.Series, b: pd.Series) -> dict:
    idx = a.index.intersection(b.index)
    d = (a[idx] - b[idx])
    p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    return {"rmse_a": float(a[idx].mean()), "rmse_b": float(b[idx].mean()), "years_a_better": int((d < 0).sum()),
            "n_years": int(len(d)), "p": p}


def build_scheme(scheme: str):
    rows, tests = [], []
    for h in HORIZONS:
        sets = {s: load_set(d, scheme) for s, d in set_dirs(h).items()}
        sets = {s: o for s, o in sets.items() if o is not None}
        if not sets:
            continue
        ref = next(iter(sets.values()))
        base = ref[ref.model == BASE]
        for s, o in sets.items():
            for m in MODELS + [ENSEMBLE_NAME]:
                g = o[o.model == m]
                r = regression_metrics(g.y_true, g.y_pred)
                rows.append({"scheme": scheme, "horizon": h, "set": s, "model": m, "rmse": r["rmse"], "r2": r["r2"],
                             "rmse_year_mean": float(yearly(o, m).mean()), "n": len(g)})
        r = regression_metrics(base.y_true, base.y_pred)
        rows.append({"scheme": scheme, "horizon": h, "set": "district_mean", "model": BASE, "rmse": r["rmse"], "r2": r["r2"],
                     "rmse_year_mean": float(yearly(ref, BASE).mean()), "n": len(base)})
        by = yearly(ref, BASE)
        for m in [ENSEMBLE_NAME] + SENSITIVITY:
            primary = m == ENSEMBLE_NAME
            for s in sets:
                tests.append({"scheme": scheme, "horizon": h, "model": m, "a": s, "b": "district_mean", "primary": primary,
                              **paired(yearly(sets[s], m), by)})
            for a, b in (("N", "Wc"), ("WcN", "Wc"), ("WcN", "N"), ("N", "L")):
                if a in sets and b in sets:
                    tests.append({"scheme": scheme, "horizon": h, "model": m, "a": a, "b": b,
                                  "primary": primary and (a, b) != ("N", "L"),
                                  **paired(yearly(sets[a], m), yearly(sets[b], m))})
    summ, tst = pd.DataFrame(rows), pd.DataFrame(tests)
    if len(tst):
        tst["p_holm"] = np.nan
        fam = tst["primary"]
        tst.loc[fam, "p_holm"] = holm(tst.loc[fam, "p"].tolist())
    return summ, tst


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    for scheme in SCHEMES:
        summ, tst = build_scheme(scheme)
        if summ.empty:
            print(f"{scheme}: нет готовых наборов")
            continue
        summ.round(3).to_csv(os.path.join(OUT, f"summary_{scheme}.csv"), index=False)
        tst.round(4).to_csv(os.path.join(OUT, f"tests_{scheme}.csv"), index=False)
        print(f"\n=== {scheme}: RMSE ансамбля по наборам (кг/га), ориентир - среднее района ===")
        e = summ[summ.model == ENSEMBLE_NAME].pivot(index="horizon", columns="set", values="rmse").reindex(HORIZONS).dropna(how="all")
        b = summ[summ.set == "district_mean"].set_index("horizon").rmse.reindex(e.index)
        e["district_mean"] = b
        print(e.round(0).to_string())
        print(f"--- лучший отдельный набор и модель по горизонтам ({scheme}) ---")
        for h in e.index:
            d = summ[(summ.horizon == h) & (summ.set != "district_mean")].sort_values("rmse").iloc[0]
            print(h, d.set, d.model, round(d.rmse), "R2", round(d.r2, 2))
        print("--- основные сравнения (ансамбль, p с поправкой Холма) ---")
        k = tst[(tst.primary) & (tst.model == ENSEMBLE_NAME)]
        print(k[["horizon", "a", "b", "rmse_a", "rmse_b", "years_a_better", "n_years", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
