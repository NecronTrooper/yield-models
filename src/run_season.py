"""
Вложенная проверка внутрисезонных прогнозов (погода и NDVI к дате прогноза) на новых наборах признаков.

Использует вложенный запуск из validation_study.py (те же схемы, подбор параметров и ансамбль), но строит выборку
из season.py: пшеница 2000-2025 без районов без пашни в окне MODIS. Результаты по каждой паре (схема, модель)
пишутся сразу в results/season/<горизонт>_<набор>/parts; готовые части пропускаются, запуск можно повторять.

Наборы: L (лаги + координаты), Wc (компактная погода + L), N (NDVI + L), WcN (компактная погода + NDVI + L).
Горизонты: jun1, jul1, jul15, aug1 (aug15 в основном анализе не используется: после 1 августа выигрыша нет).
Схемы: loyo_purged, forward, random, spatial.

  python src/run_season.py --horizon aug1 --set N --schemes loyo_purged --models Ridge,ExtraTrees
  python src/run_season.py --plan main          # основной набор запусков (loyo_purged и forward для всех сочетаний)
"""

import argparse
import json
import os
import sys
import time

import pandas as pd

os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                          # noqa: E402
import season as S                                          # noqa: E402
from data import Sample                                     # noqa: E402
from metrics import regression_metrics                      # noqa: E402
from models import model_zoo                                # noqa: E402
from validation_study import baseline_oof, run_nested, summarize   # noqa: E402

MODELS = "Ridge,KNN,SVR,MLP,ExtraTrees,XGBoost,LightGBM"
OUT_ROOT = os.path.join(C.RESULTS_DIR, "season")


def season_sample(horizon: str, set_name: str) -> Sample:
    frame = S.build_frame(horizon)
    cols = S.feature_sets(horizon, frame)[set_name]
    meta = frame[["region", "district_key", "crop", "year"]].copy()
    return Sample(X=frame[cols].copy(), y=frame[C.TARGET].copy(), groups=frame["year"].copy(),
                  meta=meta, numeric=list(cols), categorical=[])


def run_one(horizon: str, set_name: str, schemes: list, models: list, n_iter: int, n_jobs: int) -> str:
    name = f"{horizon}_{set_name}"
    out = os.path.join(OUT_ROOT, name)
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    sample = season_sample(horizon, set_name)
    zoo = model_zoo()
    print(f"== {name}: {len(sample.X)} строк, {len(sample.numeric)} признаков, схемы {schemes}", flush=True)
    for scheme in schemes:
        bpath = os.path.join(parts, f"{scheme}__baselines_oof.csv")
        if not os.path.exists(bpath):
            baseline_oof(sample, scheme, 26).to_csv(bpath, index=False)
        for m in models:
            path = os.path.join(parts, f"{scheme}__{m}_folds.csv")
            if os.path.exists(path):
                print(f"[{name} {scheme}] {m}: уже есть", flush=True)
                continue
            t0 = time.time()
            fold_df, oof = run_nested(zoo[m], sample, scheme, n_iter, 26, n_jobs)
            oof.to_csv(os.path.join(parts, f"{scheme}__{m}_oof.csv"), index=False)
            fold_df.assign(best_params=fold_df["best_params"].map(json.dumps)).to_csv(path, index=False)
            r = regression_metrics(oof.y_true, oof.y_pred)
            print(f"[{name} {scheme}] {m}: RMSE {r['rmse']:.1f}, R2 {r['r2']:.3f}, {time.time() - t0:.0f} c", flush=True)
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"horizon": horizon, "set": set_name, "schemes": schemes, "models": models, "n_iter": n_iter,
                   "n_rows": len(sample.X), "n_features": len(sample.numeric), "seed": C.SEED}, f,
                  ensure_ascii=False, indent=2)
    return name


# основной план: (набор, горизонты); Wc зависит только от последнего полного месяца (jul1 = jul15 по погоде)
MAIN_PLAN = [("N", ["aug1", "jul15", "jul1", "jun1"]), ("WcN", ["aug1", "jul15", "jul1", "jun1"]),
             ("Wc", ["aug1", "jul1", "jun1"]), ("L", ["jul1"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", choices=list(S.HORIZONS))
    ap.add_argument("--set", dest="set_name", choices=["L", "Wc", "N", "WcN"])
    ap.add_argument("--schemes", default="loyo_purged,forward")
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--plan", choices=["main"], default=None)
    a = ap.parse_args()
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    models, schemes = a.models.split(","), a.schemes.split(",")
    if a.plan == "main":
        for set_name, horizons in MAIN_PLAN:
            for h in horizons:
                run_one(h, set_name, schemes, models, a.n_iter, a.n_jobs)
        return
    if not (a.horizon and a.set_name):
        raise SystemExit("нужны --horizon и --set или --plan main")
    run_one(a.horizon, a.set_name, schemes, models, a.n_iter, a.n_jobs)


if __name__ == "__main__":
    main()
