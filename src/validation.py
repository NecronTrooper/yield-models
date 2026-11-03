"""
Схемы проверки и вложенный подбор гиперпараметров.

Две схемы внешней 10-кратной проверки:
  random  - KFold(10, shuffle) по строкам (требование задания);
  by_year - GroupKFold(10) по годам: все районы одного года попадают в один фолд, то есть
            модель проверяется на годах, которых не видела (честная оценка прогноза нового сезона).
Подбор параметров идёт ВНУТРИ обучающей части каждого внешнего фолда (3-кратный поиск); схема
внутренней проверки совпадает с внешней (для by_year - группировка по годам), чтобы подбор не
«подглядывал» в соседние районы того же года.
"""

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV

import config as C
from metrics import regression_metrics
from models import ModelSpec, build_pipeline, prefixed_space

SCHEMES = ("random", "by_year")


def outer_splits(scheme: str, n_rows: int, groups: pd.Series, n_folds: int = C.N_OUTER_FOLDS, seed: int = C.SEED):
    if scheme == "random":
        return list(KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(n_rows)))
    if scheme == "by_year":
        return list(GroupKFold(n_folds).split(np.arange(n_rows), groups=groups))
    raise ValueError(scheme)


def _inner_cv(scheme: str, n_inner: int, seed: int):
    return KFold(n_inner, shuffle=True, random_state=seed) if scheme == "random" else GroupKFold(n_inner)


def run_model(spec: ModelSpec, sample, scheme: str, n_iter: int, n_folds: int = C.N_OUTER_FOLDS,
              n_inner: int = 3, n_jobs: int = 1, seed: int = C.SEED):
    """Вложенная проверка одной модели. Возвращает (метрики по фолдам, предсказания вне обучения)."""
    X, y, g, meta = sample.X, sample.y, sample.groups, sample.meta
    splits = outer_splits(scheme, len(X), g, n_folds, seed)
    fold_rows, oof_parts = [], []
    for k, (tr, te) in enumerate(splits):
        t0 = time.time()
        pipe = build_pipeline(spec, sample.numeric, sample.categorical, seed, 1)
        search = RandomizedSearchCV(
            pipe, prefixed_space(spec), n_iter=n_iter, cv=_inner_cv(scheme, n_inner, seed),
            scoring="neg_root_mean_squared_error", n_jobs=n_jobs, random_state=seed, refit=True, error_score="raise")
        fit_kwargs = {"groups": g.iloc[tr].values} if scheme == "by_year" else {}
        search.fit(X.iloc[tr], y.iloc[tr], **fit_kwargs)
        pred = search.predict(X.iloc[te])
        m = regression_metrics(y.iloc[te].values, pred)
        fold_rows.append({
            "model": spec.name, "scheme": scheme, "fold": k, **m,
            "n_train": len(tr), "n_test": len(te), "inner_rmse": -search.best_score_,
            "best_params": {kk.replace("model__", ""): _py(v) for kk, v in search.best_params_.items()},
            "seconds": round(time.time() - t0, 1),
        })
        oof_parts.append(meta.iloc[te].assign(model=spec.name, scheme=scheme, fold=k,
                                              y_true=y.iloc[te].values, y_pred=pred))
    return pd.DataFrame(fold_rows), pd.concat(oof_parts, ignore_index=True)


def run_baselines(sample, scheme: str, n_folds: int = C.N_OUTER_FOLDS, seed: int = C.SEED):
    """Простые ориентиры на тех же фолдах: среднее по обучающей части, среднее района, урожайность прошлого года."""
    X, y, g, meta = sample.X, sample.y, sample.groups, sample.meta
    splits = outer_splits(scheme, len(X), g, n_folds, seed)
    rows, oof = [], []
    for k, (tr, te) in enumerate(splits):
        mean_all = float(y.iloc[tr].mean())
        key = meta["region"] + "|" + meta["district_key"] + "|" + meta["crop"]
        by_district = y.iloc[tr].groupby(key.iloc[tr]).mean()
        preds = {
            "Baseline: среднее": np.full(len(te), mean_all),
            "Baseline: среднее района": key.iloc[te].map(by_district).fillna(mean_all).values,
            "Baseline: прошлый год": X["yield_kgha_lag1"].iloc[te].fillna(mean_all).values
            if "yield_kgha_lag1" in X else np.full(len(te), mean_all),
        }
        for name, p in preds.items():
            rows.append({"model": name, "scheme": scheme, "fold": k, **regression_metrics(y.iloc[te].values, p),
                         "n_train": len(tr), "n_test": len(te), "inner_rmse": np.nan, "best_params": {}, "seconds": 0.0})
            oof.append(meta.iloc[te].assign(model=name, scheme=scheme, fold=k, y_true=y.iloc[te].values, y_pred=p))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


def _py(v):
    return v.item() if hasattr(v, "item") else v
