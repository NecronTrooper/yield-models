"""
Проверка «вперёд по времени» (expanding window): обучение на годах < T, тест на году T.

Это строгая имитация прогноза: в обучении нет ни одного года из будущего, а лаги обучающих строк
ссылаются только на прошлое. Нужна как контроль к схеме by_year (GroupKFold по годам), где в обучении
могут быть годы после тестового, а лаги обучающих строк могут содержать цели тестового года.

  python src/forward.py --scope wheat --features A --name wheat_forward_A
Для сравнения с by_year берутся предсказания из results/<--compare>/parts/by_year__<модель>_oof.csv
на тех же тестовых годах.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                    # noqa: E402
from data import build_sample, load_dataset           # noqa: E402
from metrics import regression_metrics                # noqa: E402
from models import build_pipeline, model_zoo, prefixed_space  # noqa: E402


def forward_splits(years: pd.Series, first_test_year: int):
    """Список (индексы обучения, индексы теста, год теста)."""
    out = []
    for t in sorted(y for y in years.unique() if y >= first_test_year):
        tr = np.flatnonzero(years.values < t)
        te = np.flatnonzero(years.values == t)
        if len(tr) and len(te):
            out.append((tr, te, int(t)))
    return out


def baseline_preds(sample, tr, te):
    y, meta, X = sample.y, sample.meta, sample.X
    mean_all = float(y.iloc[tr].mean())
    key = meta["region"] + "|" + meta["district_key"] + "|" + meta["crop"]
    by_district = y.iloc[tr].groupby(key.iloc[tr]).mean()
    out = {"Baseline: среднее": np.full(len(te), mean_all),
           "Baseline: среднее района": key.iloc[te].map(by_district).fillna(mean_all).values}
    if "yield_kgha_lag1" in X:
        out["Baseline: прошлый год"] = X["yield_kgha_lag1"].iloc[te].fillna(mean_all).values
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=list(C.CROP_SCOPES), default="wheat")
    ap.add_argument("--features", default="A")
    ap.add_argument("--models", default="Ridge,ExtraTrees,HistGradientBoosting,LightGBM")
    ap.add_argument("--first-test-year", type=int, default=2005)
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--name", default=None)
    ap.add_argument("--compare", default="wheat_A", help="запуск с предсказаниями by_year для сравнения на тех же годах")
    a = ap.parse_args()

    name = a.name or f"{a.scope}_forward_{a.features}"
    out = os.path.join(C.RESULTS_DIR, name)
    os.makedirs(os.path.join(out, "parts"), exist_ok=True)
    sample = build_sample(load_dataset(), a.scope, a.features)
    splits = forward_splits(sample.groups, a.first_test_year)
    zoo = model_zoo()
    print(f"Выборка {len(sample.X)} строк; тестовые годы {splits[0][2]}-{splits[-1][2]} ({len(splits)} шагов)", flush=True)

    oof = []
    for tr, te, year in splits:
        for bname, p in baseline_preds(sample, tr, te).items():
            oof.append(sample.meta.iloc[te].assign(model=bname, test_year=year, y_true=sample.y.iloc[te].values, y_pred=p))
    for m in a.models.split(","):
        path = os.path.join(out, "parts", f"{m}_oof.csv")
        if os.path.exists(path):
            oof.append(pd.read_csv(path)); print(f"{m}: уже есть", flush=True); continue
        t0, rows, params = time.time(), [], []
        for tr, te, year in splits:
            pipe = build_pipeline(zoo[m], sample.numeric, sample.categorical, C.SEED, 1)
            search = RandomizedSearchCV(pipe, prefixed_space(zoo[m]), n_iter=a.n_iter, cv=GroupKFold(3),
                                        scoring="neg_root_mean_squared_error", n_jobs=a.n_jobs,
                                        random_state=C.SEED, refit=True, error_score="raise")
            search.fit(sample.X.iloc[tr], sample.y.iloc[tr], groups=sample.groups.iloc[tr].values)
            pred = search.predict(sample.X.iloc[te])
            rows.append(sample.meta.iloc[te].assign(model=m, test_year=year, y_true=sample.y.iloc[te].values, y_pred=pred))
            params.append({"test_year": year, **{k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                                 for k, v in search.best_params_.items()}})
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(path, index=False)
        pd.DataFrame(params).to_csv(os.path.join(out, "parts", f"{m}_params.csv"), index=False)
        oof.append(df)
        r = regression_metrics(df.y_true, df.y_pred)
        print(f"{m}: RMSE {r['rmse']:.1f}, R2 {r['r2']:.3f}, {time.time() - t0:.0f} c", flush=True)

    allp = pd.concat(oof, ignore_index=True)
    allp.to_csv(os.path.join(out, "oof_all.csv"), index=False)

    # Итог: RMSE/R2 по всем тестовым предсказаниям и среднее по годам
    summ = []
    for m, d in allp.groupby("model"):
        r = regression_metrics(d.y_true, d.y_pred)
        per_year = d.groupby("test_year").apply(lambda g: regression_metrics(g.y_true, g.y_pred)["rmse"], include_groups=False)
        summ.append({"model": m, "rmse_pooled": r["rmse"], "r2_pooled": r["r2"], "mae_pooled": regression_metrics(d.y_true, d.y_pred)["mae"],
                     "rmse_year_mean": per_year.mean(), "rmse_year_std": per_year.std(), "n_test": len(d)})
    s = pd.DataFrame(summ).sort_values("rmse_pooled")

    # Те же годы и модели в схеме by_year (GroupKFold)
    cmp_rows = []
    for m in a.models.split(","):
        p = os.path.join(C.RESULTS_DIR, a.compare, "parts", f"by_year__{m}_oof.csv")
        if os.path.exists(p):
            b = pd.read_csv(p)
            b = b[b.year >= a.first_test_year]
            r = regression_metrics(b.y_true, b.y_pred)
            cmp_rows.append({"model": m, "rmse_pooled_by_year_same_years": r["rmse"], "r2_pooled_by_year_same_years": r["r2"]})
    if cmp_rows:
        s = s.merge(pd.DataFrame(cmp_rows), on="model", how="left")
    s.round(3).to_csv(os.path.join(out, "forward_summary.csv"), index=False)
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "n_rows": len(sample.X), "n_features": len(sample.numeric),
                   "test_years": [splits[0][2], splits[-1][2]], "seed": C.SEED}, f, ensure_ascii=False, indent=2)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
