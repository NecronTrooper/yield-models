"""
Быстрый контрольный тест: добавляет ли NDVI что-то к погоде и лагам при честной проверке на не виденных годах?

Разведка, не итог для статьи: гиперпараметры зафиксированы (взяты из эксперимента «доза-эффект», run_info.json),
подбор параметров во вложенном цикле не выполняется. Проверка: исключение года T и пяти следующих лет из обучения
(T+1...T+5, как в основной работе), 2000-2025. Наборы: L (лаги + координаты), W (погода к дате + L),
N (NDVI к дате + L), WN (погода + NDVI + L). Горизонты: 1 июня, 1 июля, 1 августа.

  python src/season_quicktest.py            -> results/season_quick/{summary,yearly,paired}.csv
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
import season as S

PURGE = 5
OUT_DIR = os.path.join(C.RESULTS_DIR, "season_quick")
LGBM_PARAMS = dict(colsample_bytree=0.9042, learning_rate=0.0249, min_child_samples=11, n_estimators=539,
                   num_leaves=34, reg_alpha=0.0425, reg_lambda=0.0031, subsample=0.7476)


def make_models(n_jobs: int) -> dict:
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "Ridge": lambda: make_pipeline(imp(), StandardScaler(), Ridge(alpha=988.0)),
        "ExtraTrees": lambda: make_pipeline(imp(), ExtraTreesRegressor(
            n_estimators=300, max_depth=20, max_features=0.42, min_samples_leaf=1, n_jobs=n_jobs, random_state=C.SEED)),
        "LightGBM": lambda: make_pipeline(imp(), LGBMRegressor(
            **LGBM_PARAMS, subsample_freq=1, n_jobs=n_jobs, verbosity=-1, random_state=C.SEED)),
    }


def loyo_purged(frame: pd.DataFrame, cols: list, make_model, years: list) -> np.ndarray:
    """Прогноз для каждой строки при исключении её года и T+1...T+5 из обучения."""
    y = frame[C.TARGET].to_numpy()
    yr = frame["year"].to_numpy()
    pred = np.full(len(frame), np.nan)
    for t in years:
        tr = ~np.isin(yr, list(range(t, t + PURGE + 1)))
        te = yr == t
        m = make_model()
        m.fit(frame.loc[tr, cols], y[tr])
        pred[te] = m.predict(frame.loc[te, cols])
    return pred


def district_mean(frame: pd.DataFrame, years: list) -> np.ndarray:
    key = frame["region"] + "|" + frame["district_key"]
    yr = frame["year"].to_numpy()
    y = frame[C.TARGET].to_numpy()
    pred = np.full(len(frame), np.nan)
    for t in years:
        tr = ~np.isin(yr, list(range(t, t + PURGE + 1)))
        means = pd.Series(y[tr]).groupby(key[tr].to_numpy()).mean()
        te = np.where(yr == t)[0]
        pred[te] = key.iloc[te].map(means).fillna(y[tr].mean()).to_numpy()
    return pred


def metrics(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2))), float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def yearly_rmse(frame, p):
    e = (frame[C.TARGET].to_numpy() - p) ** 2
    return pd.Series(e).groupby(frame["year"].to_numpy()).mean().pow(0.5)


def paired_for(h, models, yearly, summ):
    pairs = [("WN", "W"), ("N", "L"), ("W", "L"), ("WN", "N"), ("WcN", "Wc"), ("Wc", "L"), ("WcN", "N")]
    out = []
    for m in models:
        for s1, s2 in pairs:
            e1, e2 = yearly[(h, s1, m)], yearly[(h, s2, m)]
            diff = e1 - e2
            p = wilcoxon(e1, e2).pvalue if diff.abs().sum() > 0 else 1.0
            r = lambda s: float(summ[(summ.horizon == h) & (summ.set == s) & (summ.model == m)].rmse.iloc[0])
            out.append(dict(horizon=h, model=m, a=s1, b=s2, rmse_a=r(s1), rmse_b=r(s2),
                            years_a_better=int((diff < 0).sum()), n_years=len(diff), p_raw=float(p)))
    return pd.DataFrame(out)


def run_horizon(h, models, force=False):
    f_sum = os.path.join(OUT_DIR, f"summary_{h}.csv")
    if os.path.exists(f_sum) and not force:
        print(f"{h}: уже посчитан, пропуск", flush=True)
        return
    frame = S.build_frame(h)
    years = sorted(frame["year"].unique())
    sets = S.feature_sets(h, frame)
    y = frame[C.TARGET].to_numpy()
    rows, yearly = [], {}
    pb = district_mean(frame, years)
    rb, r2b = metrics(y, pb)
    rows.append(dict(horizon=h, set="district_mean", model="baseline", rmse=rb, r2=r2b, n=len(frame), n_feat=0))
    yearly[(h, "district_mean", "baseline")] = yearly_rmse(frame, pb)
    print(f"{h}: строк {len(frame)}, лет {years[0]}-{years[-1]}, ориентир (среднее района) RMSE {rb:.0f}", flush=True)
    for sname, cols in sets.items():
        for mname, mk in models.items():
            t0 = time.time()
            p = loyo_purged(frame, cols, mk, years)
            r, r2 = metrics(y, p)
            rows.append(dict(horizon=h, set=sname, model=mname, rmse=r, r2=r2, n=len(frame), n_feat=len(cols)))
            yearly[(h, sname, mname)] = yearly_rmse(frame, p)
            print(f"  {h} {sname:>2} {mname:<10} RMSE {r:6.1f}  R2 {r2:5.2f}  ({time.time() - t0:.0f} с)", flush=True)
    summ = pd.DataFrame(rows)
    pd.DataFrame({"|".join(k): v for k, v in yearly.items()}).to_csv(os.path.join(OUT_DIR, f"yearly_{h}.csv"))
    paired_for(h, models, yearly, summ).to_csv(os.path.join(OUT_DIR, f"paired_{h}.csv"), index=False)
    summ.to_csv(f_sum, index=False)          # пишется последним: наличие файла означает, что горизонт готов


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type=int, default=6)
    ap.add_argument("--horizons", default="jun1,jul1,aug1")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT_DIR, exist_ok=True)
    models = make_models(a.n_jobs)
    hs = a.horizons.split(",")
    for h in hs:
        run_horizon(h, models, a.force)
    summ = pd.concat([pd.read_csv(os.path.join(OUT_DIR, f"summary_{h}.csv")) for h in hs])
    summ.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    pd.concat([pd.read_csv(os.path.join(OUT_DIR, f"paired_{h}.csv")) for h in hs]).to_csv(os.path.join(OUT_DIR, "paired.csv"), index=False)
    print()
    print("RMSE по горизонтам (строки - набор, столбцы - модель):")
    for h in hs:
        t = summ[(summ.horizon == h) & (summ.model != "baseline")].pivot(index="set", columns="model", values="rmse").round(0)
        print(h, "ориентир", round(float(summ[(summ.horizon == h) & (summ.set == "district_mean")].rmse.iloc[0])))
        print(t.to_string())
    print()
    print("сохранено:", OUT_DIR)


if __name__ == "__main__":
    main()
