"""
Абляция по блокам признаков: что даёт каждый блок (климат, почва, лаги урожайности, координаты).

Для скорости берутся три модели (линейная, быстрый бустинг, бустинг sklearn) вместо всех одиннадцати;
набор A (все блоки) для сравнения берётся из запуска wheat_A (те же фолды, те же модели).

  python src/run_ablation.py --scope wheat --name wheat_ablation
Результаты по каждой (набор, схема, модель) пишутся сразу в results/<name>/parts/, запуск можно повторять.
"""

import argparse
import json
import os
import sys

import pandas as pd

os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                       # noqa: E402
from data import build_sample, load_dataset  # noqa: E402
from models import model_zoo             # noqa: E402
from validation import SCHEMES, run_model  # noqa: E402

SUBSETS = [
    "climate+soil+coords",      # A без лагов урожайности
    "climate+lags+coords",      # A без почвы
    "soil+lags+coords",         # A без погоды (то, что известно к посеву, но без зимних признаков)
    "climate",                  # только погода
    "soil+coords",              # только почва и положение
    "lags",                     # только урожайность прошлых лет
    "climate+soil",             # погода и почва, без положения и лагов
]
MODELS = ["Ridge", "HistGradientBoosting", "LightGBM"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=list(C.CROP_SCOPES), default="wheat")
    ap.add_argument("--name", default="wheat_ablation")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    out = os.path.join(C.RESULTS_DIR, a.name)
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    df = load_dataset()
    zoo = model_zoo()
    for subset in SUBSETS:
        sample = build_sample(df, a.scope, subset)
        safe = subset.replace("+", "-")
        for scheme in SCHEMES:
            for m in a.models.split(","):
                path = os.path.join(parts, f"{safe}__{scheme}__{m}_folds.csv")
                if os.path.exists(path):
                    print(f"[{subset}|{scheme}] {m}: уже есть", flush=True)
                    continue
                fold_df, _ = run_model(zoo[m], sample, scheme, a.n_iter, n_jobs=a.n_jobs)
                fold_df.assign(subset=subset, n_features=len(sample.numeric),
                               best_params=fold_df["best_params"].map(json.dumps)).to_csv(path, index=False)
                print(f"[{subset}|{scheme}] {m}: RMSE {fold_df.rmse.mean():.1f}±{fold_df.rmse.std():.1f}, "
                      f"R2 {fold_df.r2.mean():.3f}, признаков {len(sample.numeric)}", flush=True)
    with open(os.path.join(out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"scope": a.scope, "subsets": SUBSETS, "models": a.models.split(","), "n_iter": a.n_iter,
                   "seed": C.SEED}, f, ensure_ascii=False, indent=2)
    print("Готово. Сводка: python src/ablation_summary.py --name " + a.name)


if __name__ == "__main__":
    main()
