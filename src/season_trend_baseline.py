"""
Дополнительные ориентиры с трендом для внутрисезонных прогнозов: среднее района плюс общий линейный тренд по годам
и отдельный линейный тренд района. Считаются на тех же фолдах, что и модели (loyo_purged, forward); сравнение с
ансамблем на 1 августа - парный критерий Уилкоксона по годам. Этот анализ добавлен после просмотра основных
результатов (по замечанию о слабом ориентире), поэтому в семейство основных проверок не входит.

  python src/season_trend_baseline.py   ->  results/season/report/trend_baselines.csv и печать таблицы
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                                      # noqa: E402
import season_report as R                                               # noqa: E402
from metrics import regression_metrics                                  # noqa: E402
from run_season import season_sample                                    # noqa: E402
from validation_study import ENSEMBLE_NAME, holm, per_year_rmse, study_splits   # noqa: E402

COMMON = "Baseline: среднее района + общий тренд"
OWN = "Baseline: тренд района"
MIN_POINTS = 5          # меньше точек - тренд района не оценивается, берётся среднее района


def predict_common(key_tr, year_tr, y_tr, key_te, year_te):
    """Эффекты района (среднее) и один общий наклон: наклон оценивается по отклонениям внутри района."""
    d = pd.DataFrame({"k": key_tr, "t": year_tr, "y": y_tr})
    g = d.groupby("k")
    dt, dy = d.t - g.t.transform("mean"), d.y - g.y.transform("mean")
    slope = float((dt * dy).sum() / (dt ** 2).sum())
    mean_t, mean_y = g.t.mean(), g.y.mean()
    all_t, all_y = float(d.t.mean()), float(d.y.mean())
    t0 = pd.Series(key_te).map(mean_t).fillna(all_t).to_numpy()
    y0 = pd.Series(key_te).map(mean_y).fillna(all_y).to_numpy()
    return y0 + slope * (np.asarray(year_te) - t0)


def predict_own(key_tr, year_tr, y_tr, key_te, year_te):
    d = pd.DataFrame({"k": key_tr, "t": year_tr, "y": y_tr})
    all_y = float(d.y.mean())
    coef = {}
    for k, g in d.groupby("k"):
        if len(g) >= MIN_POINTS and g.t.nunique() >= 3:
            b, a = np.polyfit(g.t.to_numpy(float), g.y.to_numpy(float), 1)
            coef[k] = (a, b)
        else:
            coef[k] = (float(g.y.mean()), 0.0)
    out = []
    for k, t in zip(key_te, year_te):
        a, b = coef.get(k, (all_y, 0.0))
        out.append(a + b * t)
    return np.asarray(out)


def trend_oof(sample, scheme: str) -> pd.DataFrame:
    y, meta = sample.y, sample.meta
    key = (meta["region"] + "|" + meta["district_key"]).to_numpy()
    year = meta["year"].to_numpy()
    parts = []
    for k, (tr, te) in enumerate(study_splits(scheme, meta, 26)):
        for name, fn in ((COMMON, predict_common), (OWN, predict_own)):
            p = fn(key[tr], year[tr], y.iloc[tr].to_numpy(), key[te], year[te])
            parts.append(meta.iloc[te].assign(model=name, scheme=scheme, fold=k, y_true=y.iloc[te].values, y_pred=p))
    return pd.concat(parts, ignore_index=True)


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    sample = season_sample("aug1", "N")
    for scheme in R.SCHEMES:
        tr = trend_oof(sample, scheme)
        sets = {"Wc": R.load_set("aug1_Wc", scheme), "N": R.load_set("aug1_N", scheme), "WcN": R.load_set("aug1_WcN", scheme)}
        base = sets["N"][sets["N"].model == R.BASE]
        yrs = {R.BASE: R.yearly(sets["N"], R.BASE)}
        for name in (COMMON, OWN):
            yrs[name] = per_year_rmse(tr[tr.model == name])[name]
        for name, g in [(R.BASE, base)] + [(n, tr[tr.model == n]) for n in (COMMON, OWN)]:
            r = regression_metrics(g.y_true, g.y_pred)
            rows.append({"scheme": scheme, "kind": "baseline", "name": name, "rmse": r["rmse"], "r2": r["r2"], "n": len(g)})
        for s, o in sets.items():
            g = o[o.model == ENSEMBLE_NAME]
            r = regression_metrics(g.y_true, g.y_pred)
            rows.append({"scheme": scheme, "kind": "ensemble", "name": s, "rmse": r["rmse"], "r2": r["r2"], "n": len(g)})
        tests = []
        for s, o in sets.items():
            ey = R.yearly(o, ENSEMBLE_NAME)
            for name in (COMMON, OWN):
                tests.append({"scheme": scheme, "set": s, "baseline": name, **R.paired(ey, yrs[name])})
        t = pd.DataFrame(tests)
        # семейство поправки Холма: наборы N и WcN (и Wc) против общего тренда (один ориентир, три сравнения)
        mask = t.baseline == COMMON
        t.loc[mask, "p_holm"] = holm(t.loc[mask, "p"].tolist())
        t.to_csv(os.path.join(R.OUT, f"trend_tests_{scheme}.csv"), index=False)
        print(f"\n=== {scheme} ===")
        print(t.round(4).to_string(index=False))
    out = pd.DataFrame(rows)
    out.round(3).to_csv(os.path.join(R.OUT, "trend_baselines.csv"), index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
