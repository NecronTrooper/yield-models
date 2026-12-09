"""
Ориентиры с трендом для прогноза «вперёд по времени» (набор A, 2005-2025): среднее района плюс общий линейный тренд
и отдельный линейный тренд района. Сравнение с ансамблем - парный критерий Уилкоксона по годам.
Анализ добавлен после просмотра основных результатов, поэтому в семейство основных проверок не входит.

  python src/revision_trend.py --run wheat_forward_A --out results/rev1_stats/trend
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                                  # noqa: E402
from data import build_sample, load_dataset                         # noqa: E402
from forward import forward_splits                                  # noqa: E402
from revision_stats import KEYS, load_predictions, per_year          # noqa: E402
from season_trend_baseline import COMMON, OWN, predict_common, predict_own   # noqa: E402
from validation_study import ENSEMBLE_NAME, holm                    # noqa: E402

BASE = "Baseline: среднее района"


def trend_predictions(first_test_year: int = 2005) -> pd.DataFrame:
    s = build_sample(load_dataset(), "wheat", "A")
    meta, y = s.meta, s.y
    key = (meta["region"] + "|" + meta["district_key"]).to_numpy()
    year = meta["year"].to_numpy()
    parts = []
    for tr, te, t in forward_splits(s.groups, first_test_year):
        for name, fn in ((COMMON, predict_common), (OWN, predict_own)):
            p = fn(key[tr], year[tr], y.iloc[tr].to_numpy(), key[te], year[te])
            parts.append(meta.iloc[te][["region", "district_key", "year"]].assign(
                model=name, y_true=y.iloc[te].to_numpy(), y_pred=p))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="wheat_forward_A")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    w = load_predictions(a.run)
    tr = trend_predictions()
    for name in (COMMON, OWN):
        g = tr[tr.model == name][KEYS + ["y_pred"]].rename(columns={"y_pred": name})
        w = w.merge(g, on=KEYS, how="left", validate="one_to_one")
        assert w[name].notna().all()
    py = per_year(w)
    rows = []
    for name in (BASE, COMMON, OWN, ENSEMBLE_NAME):
        rows.append({"name": name, "rmse": float(np.sqrt(((w[name] - w.y_true) ** 2).mean())),
                     "mean_error": float((w[name] - w.y_true).mean())})
    out = pd.DataFrame(rows)
    tests = []
    for name in (COMMON, OWN):
        d = py[ENSEMBLE_NAME] - py[name]
        tests.append({"ensemble_vs": name, "years_better": int((d < 0).sum()), "n_years": len(d),
                      "p": float(wilcoxon(d).pvalue)})
    t = pd.DataFrame(tests)
    t["p_holm_2"] = holm(t.p.tolist())
    out.round(2).to_csv(os.path.join(a.out, "trend_rmse.csv"), index=False)
    t.round(4).to_csv(os.path.join(a.out, "trend_tests.csv"), index=False)
    print(out.round(1).to_string(index=False))
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
