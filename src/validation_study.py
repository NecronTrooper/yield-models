"""
Расширенное исследование схем проверки (35 фолдов) и механизма «отпечатка года».

Четыре схемы внешней проверки (число фолдов по умолчанию 35 = число лет 1991-2025):
  random       - KFold по строкам (как в основной работе, но 35 фолдов);
  loyo         - исключение одного года (GroupKFold по годам, при 35 фолдах один год на фолд);
  loyo_purged  - то же, но из обучения убираются годы T+1..T+PURGE_YEARS: лаги и скользящие средние
                 этих лет содержат цель проверочного года T (утечка через признаки урожайности);
  spatial      - GroupKFold по административным единицам: районы проверки не видны при обучении,
                 а все годы (включая год прогноза, через соседние районы) в обучении есть.

Эксперимент «доза-эффект» (dose): для каждого года T районы года делятся пополам, одна половина A -
проверочная, вторая B - «донор». В обучение входят все остальные годы (c вырезанием T+1..T+PURGE_YEARS при
purge) и доля q строк донора. q=0 соответствует проверке по годам, q=1 - тому, что видит модель при случайном
разбиении (все остальные районы того же года в обучении). Проверочные строки одни и те же при всех q, поэтому
различия RMSE вызваны только объёмом информации о том же годе. Гиперпараметры фиксированы (из основной работы).

  python src/validation_study.py nested --name wheat_study35 --models Ridge,HistGradientBoosting,LightGBM
  python src/validation_study.py dose --name wheat_dose --models Ridge,HistGradientBoosting,LightGBM
  python src/validation_study.py summary --name wheat_study35
"""

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV

os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                              # noqa: E402
from data import build_sample, load_dataset                     # noqa: E402
from metrics import regression_metrics                          # noqa: E402
from models import build_pipeline, model_zoo, prefixed_space    # noqa: E402

SCHEMES = ("random", "loyo", "loyo_purged", "spatial")
PURGE_YEARS = 5            # roll5 ссылается на пять предыдущих лет
FORWARD_MIN_TRAIN_YEARS = 8   # схема forward (внутрисезонные прогнозы 2000-2025): первый тестовый год 2008
N_FOLDS = 35
Q_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


# ----------------------------------------------------------------------------- разбиения

def unit_codes(meta: pd.DataFrame) -> np.ndarray:
    """Целочисленный код административной единицы (область + район)."""
    return pd.factorize(meta["region"].astype(str) + "|" + meta["district_key"].astype(str))[0]


def purged_train(years: np.ndarray, test_year: int, horizon: int = PURGE_YEARS) -> np.ndarray:
    """Индексы обучения: все годы, кроме T..T+horizon."""
    return np.flatnonzero((years < test_year) | (years > test_year + horizon))


def study_splits(scheme: str, meta: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = C.SEED):
    """Список (индексы обучения, индексы теста, группа) для внешней проверки. Группа - год или код единицы."""
    n = len(meta)
    years = meta["year"].to_numpy()
    if scheme == "random":
        return [(tr, te) for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(n))]
    if scheme == "loyo":
        return list(GroupKFold(n_folds).split(np.arange(n), groups=years))
    if scheme == "spatial":
        return list(GroupKFold(n_folds).split(np.arange(n), groups=unit_codes(meta)))
    if scheme == "loyo_purged":
        return [(purged_train(years, int(t)), np.flatnonzero(years == t)) for t in np.unique(years)]
    if scheme == "forward":
        # обучение на годах < T, тест на году T; первые FORWARD_MIN_TRAIN_YEARS лет только обучающие
        first = int(years.min()) + FORWARD_MIN_TRAIN_YEARS
        return [(np.flatnonzero(years < t), np.flatnonzero(years == t)) for t in np.unique(years) if int(t) >= first]
    raise ValueError(scheme)


def purged_inner_splits(years_tr: np.ndarray, n_inner: int = 3, horizon: int = PURGE_YEARS):
    """Внутренняя проверка по годам: непрерывные блоки лет; после блока вырезаются horizon лет, лаги которых
    содержат цели проверочного блока (разбросанные годы вырезали бы почти всё обучение)."""
    uniq = np.unique(years_tr)
    out = []
    for block in np.array_split(uniq, n_inner):
        if len(block) == 0:
            continue
        lo, hi = block.min(), block.max()
        te = np.flatnonzero((years_tr >= lo) & (years_tr <= hi))
        tr = np.flatnonzero((years_tr < lo) | (years_tr > hi + horizon))
        if len(tr):
            out.append((tr, te))
    return out


def inner_cv(scheme: str, meta_tr: pd.DataFrame, n_inner: int, seed: int):
    """Возвращает (cv, fit_kwargs) для вложенного поиска, согласованного с внешней схемой."""
    if scheme == "random":
        return KFold(n_inner, shuffle=True, random_state=seed), {}
    if scheme == "loyo":
        return GroupKFold(n_inner), {"groups": meta_tr["year"].to_numpy()}
    if scheme == "spatial":
        return GroupKFold(n_inner), {"groups": unit_codes(meta_tr)}
    if scheme == "loyo_purged":
        return purged_inner_splits(meta_tr["year"].to_numpy(), n_inner), {}
    if scheme == "forward":
        return GroupKFold(n_inner), {"groups": meta_tr["year"].to_numpy()}   # как в forward.py
    raise ValueError(scheme)


# ----------------------------------------------------------------------------- вложенная проверка

def run_nested(spec, sample, scheme: str, n_iter: int, n_folds: int, n_jobs: int, n_inner: int = 3,
               seed: int = C.SEED):
    """Вложенная проверка одной модели. Возвращает (метрики по фолдам, предсказания вне обучения)."""
    X, y, meta = sample.X, sample.y, sample.meta
    folds, oof = [], []
    for k, (tr, te) in enumerate(study_splits(scheme, meta, n_folds, seed)):
        t0 = time.time()
        cv, fit_kwargs = inner_cv(scheme, meta.iloc[tr].reset_index(drop=True), n_inner, seed)
        pipe = build_pipeline(spec, sample.numeric, sample.categorical, seed, 1)
        search = RandomizedSearchCV(pipe, prefixed_space(spec), n_iter=n_iter, cv=cv,
                                    scoring="neg_root_mean_squared_error", n_jobs=n_jobs,
                                    random_state=seed, refit=True, error_score="raise")
        search.fit(X.iloc[tr], y.iloc[tr], **fit_kwargs)
        pred = search.predict(X.iloc[te])
        folds.append({"model": spec.name, "scheme": scheme, "fold": k, **regression_metrics(y.iloc[te], pred),
                      "n_train": len(tr), "n_test": len(te), "inner_rmse": -search.best_score_,
                      "best_params": {kk.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                      for kk, v in search.best_params_.items()},
                      "seconds": round(time.time() - t0, 1)})
        oof.append(meta.iloc[te].assign(model=spec.name, scheme=scheme, fold=k, y_true=y.iloc[te].values,
                                        y_pred=pred))
    return pd.DataFrame(folds), pd.concat(oof, ignore_index=True)


def baseline_oof(sample, scheme: str, n_folds: int, seed: int = C.SEED) -> pd.DataFrame:
    """Простые ориентиры на тех же фолдах (среднее района считается только по обучающей части)."""
    y, meta, X = sample.y, sample.meta, sample.X
    key = meta["region"] + "|" + meta["district_key"]
    parts = []
    for k, (tr, te) in enumerate(study_splits(scheme, meta, n_folds, seed)):
        mean_all = float(y.iloc[tr].mean())
        by_district = y.iloc[tr].groupby(key.iloc[tr]).mean()
        preds = {"Baseline: среднее района": key.iloc[te].map(by_district).fillna(mean_all).values}
        if "yield_kgha_lag1" in X:
            preds["Baseline: прошлый год"] = X["yield_kgha_lag1"].iloc[te].fillna(mean_all).values
        for name, p in preds.items():
            parts.append(meta.iloc[te].assign(model=name, scheme=scheme, fold=k, y_true=y.iloc[te].values, y_pred=p))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- доза-эффект

def dose_splits(meta: pd.DataFrame, q_levels=Q_LEVELS, purge: bool = True, seed: int = C.SEED):
    """Список словарей {year, half, q, tr, te}. Проверочные строки не зависят от q; доноры вложены по q."""
    rng = np.random.default_rng(seed)
    years = meta["year"].to_numpy()
    out = []
    for t in np.unique(years):
        idx = rng.permutation(np.flatnonzero(years == t))
        h = len(idx) // 2
        halves = (idx[:h], idx[h:])
        if purge:
            other = purged_train(years, int(t))
        else:
            other = np.flatnonzero(years != t)
        for half in (0, 1):
            te, donor = halves[half], halves[1 - half]
            if len(te) == 0:
                continue
            for q in q_levels:
                k = int(round(q * len(donor)))
                out.append({"year": int(t), "half": half, "q": float(q),
                            "tr": np.concatenate([other, donor[:k]]), "te": te})
    return out


def frozen_params(model: str, run: str = "wheat_A", scheme: str = "by_year") -> dict:
    """Гиперпараметры фолда с наименьшей внутренней ошибкой в основной работе (для эксперимента доза-эффект)."""
    path = os.path.join(C.RESULTS_DIR, run, "parts", f"{scheme}__{model}_folds.csv")
    df = pd.read_csv(path)
    row = df.loc[df["inner_rmse"].idxmin()]
    return json.loads(row["best_params"]) if isinstance(row["best_params"], str) else dict(row["best_params"])


def _fit_predict(spec, params, sample, tr, te, seed):
    pipe = build_pipeline(spec, sample.numeric, sample.categorical, seed, 1)
    pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
    pipe.fit(sample.X.iloc[tr], sample.y.iloc[tr])
    return pipe.predict(sample.X.iloc[te])


def run_dose(spec, params, sample, q_levels, purge: bool, seeds, n_jobs: int) -> pd.DataFrame:
    jobs = []
    for s in seeds:
        for d in dose_splits(sample.meta, q_levels, purge, s):
            jobs.append((s, d))
    preds = Parallel(n_jobs=n_jobs)(
        delayed(_fit_predict)(spec, params, sample, d["tr"], d["te"], C.SEED) for _, d in jobs)
    rows = []
    for (s, d), p in zip(jobs, preds):
        yt = sample.y.iloc[d["te"]].to_numpy()
        rows.append({"model": spec.name, "purge": purge, "seed": s, "year": d["year"], "half": d["half"],
                     "q": d["q"], "n_train": len(d["tr"]), "n_test": len(d["te"]),
                     "sse": float(np.sum((yt - p) ** 2))})
    return pd.DataFrame(rows)


def dose_summary(rows: pd.DataFrame, n_boot: int = 2000, seed: int = C.SEED) -> pd.DataFrame:
    """RMSE по q (все проверочные строки вместе) и интервал по бутстрепу лет; разность с q=0."""
    rng = np.random.default_rng(seed)
    out = []
    for (m, purge), d in rows.groupby(["model", "purge"]):
        by = d.groupby(["year", "q"]).agg(sse=("sse", "sum"), n=("n_test", "sum")).reset_index()
        piv_sse = by.pivot(index="year", columns="q", values="sse")
        piv_n = by.pivot(index="year", columns="q", values="n")
        qs = list(piv_sse.columns)
        years = piv_sse.index.to_numpy()
        point = {q: float(np.sqrt(piv_sse[q].sum() / piv_n[q].sum())) for q in qs}
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(years), len(years))
            boots.append({q: float(np.sqrt(piv_sse[q].to_numpy()[pick].sum() / piv_n[q].to_numpy()[pick].sum()))
                          for q in qs})
        bd = pd.DataFrame(boots)
        for q in qs:
            diff = bd[q] - bd[qs[0]]
            out.append({"model": m, "purge": purge, "q": q, "rmse": point[q],
                        "ci_lo": float(bd[q].quantile(0.025)), "ci_hi": float(bd[q].quantile(0.975)),
                        "delta_vs_q0": point[q] - point[qs[0]],
                        "delta_lo": float(diff.quantile(0.025)), "delta_hi": float(diff.quantile(0.975))})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- сводка

def holm(pvals: list) -> list:
    """Поправка Холма-Бонферрони (возвращает скорректированные p-значения в исходном порядке)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def per_year_rmse(oof: pd.DataFrame) -> pd.DataFrame:
    """RMSE по годам: строки - годы, столбцы - модели."""
    g = oof.assign(se=(oof.y_true - oof.y_pred) ** 2).groupby(["year", "model"]).se.mean() ** 0.5
    return g.unstack("model")


def paired_tests(oof: pd.DataFrame, reference: str = None) -> pd.DataFrame:
    """Парные тесты Уилкоксона по годам между моделями (или против ориентира) с поправкой Холма."""
    py = per_year_rmse(oof).dropna(axis=1)
    models = [c for c in py.columns]
    pairs = [(reference, m) for m in models if m != reference] if reference else list(itertools.combinations(models, 2))
    rows = []
    for a, b in pairs:
        d = py[a] - py[b]
        p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        rows.append({"a": a, "b": b, "rmse_a": py[a].mean(), "rmse_b": py[b].mean(),
                     "years_a_better": int((d < 0).sum()), "n_years": len(d), "p": float(p)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p"].tolist())
    return df


ENSEMBLE_NAME = "Ансамбль: среднее моделей"


def add_ensemble(oof: pd.DataFrame, members: list, name: str = ENSEMBLE_NAME) -> pd.DataFrame:
    """Добавляет ансамбль из равновесного среднего предсказаний моделей (веса не подбираются, утечки нет).
    Предсказания разных моделей одной схемы лежат в одном порядке строк (одни и те же фолды)."""
    parts = []
    for scheme, d in oof.groupby("scheme"):
        base = None
        preds = []
        for m in members:
            g = d[d.model == m].reset_index(drop=True)
            if g.empty:
                continue
            if base is None:
                base = g
            elif len(g) != len(base) or not (g.y_true.values == base.y_true.values).all()                     or not (g.year.values == base.year.values).all():
                raise ValueError(f"строки моделей {m} и {members[0]} в схеме {scheme} не совпадают")
            preds.append(g.y_pred.values)
        if len(preds) >= 2:
            parts.append(base.assign(model=name, y_pred=np.mean(preds, axis=0)))
    return pd.concat([oof] + parts, ignore_index=True) if parts else oof


def summarize(name: str, include: list = None):
    out = os.path.join(C.RESULTS_DIR, name)
    parts = os.path.join(out, "parts")
    oof = pd.concat([pd.read_csv(os.path.join(parts, f)) for f in sorted(os.listdir(parts)) if f.endswith("_oof.csv")],
                    ignore_index=True)
    if include:
        oof = oof[oof.model.isin(include) | oof.model.str.startswith("Baseline")]
        oof = add_ensemble(oof, include)
    rows, tests = [], []
    for scheme, d in oof.groupby("scheme"):
        for m, g in d.groupby("model"):
            r = regression_metrics(g.y_true, g.y_pred)
            py = per_year_rmse(g.assign(model=m))[m]
            rows.append({"scheme": scheme, "model": m, "rmse_pooled": r["rmse"], "r2_pooled": r["r2"],
                         "mae_pooled": r["mae"], "rmse_year_mean": py.mean(), "rmse_year_sd": py.std(), "n": len(g)})
        t = paired_tests(d, reference="Baseline: среднее района")
        tests.append(t.assign(scheme=scheme, kind="vs_baseline"))
        t2 = paired_tests(d[~d.model.str.startswith("Baseline")])
        tests.append(t2.assign(scheme=scheme, kind="between_models"))
    s = pd.DataFrame(rows)
    piv = s.pivot(index="model", columns="scheme", values="rmse_pooled")
    for sc in list(piv.columns):
        if sc != "random" and "random" in piv.columns:
            piv[f"gap_{sc}_%"] = 100 * (piv[sc] / piv["random"] - 1)
    s.round(3).to_csv(os.path.join(out, "summary.csv"), index=False)
    piv.round(1).to_csv(os.path.join(out, "scheme_gap.csv"))
    pd.concat(tests, ignore_index=True).round(4).to_csv(os.path.join(out, "paired_tests.csv"), index=False)
    print(piv.round(1).to_string())
    return s, piv


# ----------------------------------------------------------------------------- командная строка

def cmd_nested(a):
    out = os.path.join(C.RESULTS_DIR, a.name)
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    sample = build_sample(load_dataset(), a.scope, a.features)
    zoo = model_zoo()
    for scheme in a.schemes.split(","):
        bpath = os.path.join(parts, f"{scheme}__baselines_oof.csv")
        if not os.path.exists(bpath):
            baseline_oof(sample, scheme, a.n_folds).to_csv(bpath, index=False)
        for m in a.models.split(","):
            path = os.path.join(parts, f"{scheme}__{m}_folds.csv")
            if os.path.exists(path):
                print(f"[{scheme}] {m}: уже есть", flush=True)
                continue
            t0 = time.time()
            fold_df, oof = run_nested(zoo[m], sample, scheme, a.n_iter, a.n_folds, a.n_jobs)
            oof.to_csv(os.path.join(parts, f"{scheme}__{m}_oof.csv"), index=False)
            fold_df.assign(best_params=fold_df["best_params"].map(json.dumps)).to_csv(path, index=False)
            r = regression_metrics(oof.y_true, oof.y_pred)
            print(f"[{scheme}] {m}: RMSE {r['rmse']:.1f}, R2 {r['r2']:.3f}, {time.time() - t0:.0f} c", flush=True)
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "n_rows": len(sample.X), "n_features": len(sample.numeric),
                   "purge_years": PURGE_YEARS, "seed": C.SEED}, f, ensure_ascii=False, indent=2)
    summarize(a.name, a.include.split(",") if a.include else None)


def cmd_dose(a):
    out = os.path.join(C.RESULTS_DIR, a.name)
    os.makedirs(out, exist_ok=True)
    sample = build_sample(load_dataset(), a.scope, a.features)
    zoo = model_zoo()
    seeds = [C.SEED + i for i in range(a.n_seeds)]
    parts = []
    for m in a.models.split(","):
        params = frozen_params(m)
        for purge in (True, False):
            t0 = time.time()
            parts.append(run_dose(zoo[m], params, sample, Q_LEVELS, purge, seeds, a.n_jobs))
            print(f"{m} purge={purge}: {time.time() - t0:.0f} c", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows.to_csv(os.path.join(out, "dose_rows.csv"), index=False)
    s = dose_summary(rows)
    s.round(3).to_csv(os.path.join(out, "dose_summary.csv"), index=False)
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "q_levels": list(Q_LEVELS), "purge_years": PURGE_YEARS,
                   "params": {m: frozen_params(m) for m in a.models.split(",")}}, f, ensure_ascii=False, indent=2)
    print(s.round(1).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("nested", "dose", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True)
        p.add_argument("--scope", choices=list(C.CROP_SCOPES), default="wheat")
        p.add_argument("--features", default="A")
        p.add_argument("--models", default="Ridge,HistGradientBoosting,LightGBM")
        p.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        p.add_argument("--include", default=None, help="модели для сводки и ансамбля (через запятую); по умолчанию все")
        if name == "nested":
            p.add_argument("--schemes", default=",".join(SCHEMES))
            p.add_argument("--n-folds", type=int, default=N_FOLDS)
            p.add_argument("--n-iter", type=int, default=15)
        if name == "dose":
            p.add_argument("--n-seeds", type=int, default=3)
    a = ap.parse_args()
    {"nested": cmd_nested, "dose": cmd_dose,
     "summary": lambda x: summarize(x.name, x.include.split(",") if x.include else None)}[a.cmd](a)


if __name__ == "__main__":
    main()
