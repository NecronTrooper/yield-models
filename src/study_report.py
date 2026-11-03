"""
Числа раздела 4 статьи, которые не входят в сводные таблицы run_study / validation_study:
ранговая корреляция моделей между схемами, число значимых пар, разложение ошибки ансамбля на общую для года
и внутригодовую составляющие, ошибки по годам и областям, наклон «прогноз - факт».

  python src/study_report.py            (читает results/wheat_study35, пишет results/wheat_study35/study_report.json)
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C

MODELS = ["Ridge", "KNN", "SVR", "MLP", "ExtraTrees", "LightGBM", "XGBoost"]
ENS = "Ансамбль: среднее моделей"


def error_decomposition(year: np.ndarray, err: np.ndarray) -> dict:
    """Делит сумму квадратов ошибок на составляющую общего для года сдвига и остаток внутри года.
    Тождество: sum(err^2) = sum(year_mean^2) + sum((err - year_mean)^2) (перекрёстное слагаемое равно нулю)."""
    df = pd.DataFrame({"year": year, "err": err})
    ym = df.groupby("year").err.transform("mean")
    total = float((df.err ** 2).sum())
    between = float((ym ** 2).sum())
    within = float(((df.err - ym) ** 2).sum())
    return {"share_year_component": between / total, "share_within_year": within / total,
            "rmse_within_year": float(np.sqrt(within / len(df)))}


def build(study_dir: str) -> dict:
    s = pd.read_csv(os.path.join(study_dir, "summary.csv"))
    P = s.pivot(index="model", columns="scheme", values="rmse_pooled")
    out = {}
    rho = lambda a, b, ms: float(spearmanr(P.loc[ms, a], P.loc[ms, b]).correlation)
    out["spearman_random_loyo_7models"] = rho("random", "loyo", MODELS)
    out["spearman_random_spatial_7models"] = rho("random", "spatial", MODELS)
    out["spearman_random_loyo_with_ensemble"] = rho("random", "loyo", MODELS + [ENS])

    t = pd.read_csv(os.path.join(study_dir, "paired_tests.csv"))
    bm = t[t.kind == "between_models"]
    single = bm[~bm.a.str.startswith("Ансамбль") & ~bm.b.str.startswith("Ансамбль")]
    out["significant_pairs_of_21"] = {k: int(v) for k, v in single.groupby("scheme").p_holm.apply(lambda x: (x < 0.05).sum()).items()}
    out["min_p_holm_single_models"] = {k: round(float(v), 3) for k, v in single.groupby("scheme").p_holm.min().items()}

    O = {m: pd.read_csv(os.path.join(study_dir, "parts", f"loyo__{m}_oof.csv")) for m in MODELS}
    ref = O["Ridge"]
    for m in MODELS:
        assert (O[m].y_true.values == ref.y_true.values).all() and (O[m].year.values == ref.year.values).all()
    pred = np.mean([O[m].y_pred.values for m in MODELS], axis=0)
    e = ref[["region", "year", "y_true"]].assign(pred=pred)
    e["err"] = e.pred - e.y_true
    out["ensemble_loyo_rmse"] = float(np.sqrt((e.err ** 2).mean()))
    out["decomposition"] = error_decomposition(e.year.values, e.err.values)

    yr = e.groupby("year").err.agg(rmse=lambda x: float(np.sqrt((x ** 2).mean())), bias="mean")
    out["by_year"] = {int(y): {"rmse": round(float(r.rmse)), "bias": round(float(r.bias))} for y, r in yr.iterrows()}
    rg = e.groupby("region").apply(lambda g: pd.Series({"rmse": np.sqrt((g.err ** 2).mean()), "bias": g.err.mean(),
                                                         "mean_yield": g.y_true.mean()}), include_groups=False)
    out["by_region"] = {k: {kk: round(float(vv), 1) for kk, vv in r.items()} for k, r in rg.iterrows()}
    out["observed_range"] = [float(e.y_true.min()), float(e.y_true.max())]
    out["forecast_p5_p95"] = [float(np.percentile(e.pred, 5)), float(np.percentile(e.pred, 95))]
    out["slope_forecast_on_fact"] = float(np.polyfit(e.y_true, e.pred, 1)[0])
    E = pd.DataFrame({m: O[m].y_pred.values - ref.y_true.values for m in MODELS})
    c = E.corr().values[np.triu_indices(len(MODELS), 1)]
    out["error_correlation_range_7models"] = [float(c.min()), float(c.max())]
    return out


if __name__ == "__main__":
    d = os.path.join(C.RESULTS_DIR, "wheat_study35")
    res = build(d)
    with open(os.path.join(d, "study_report.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k not in ("by_year",)}, ensure_ascii=False, indent=1)[:1800])
