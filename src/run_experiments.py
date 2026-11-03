"""
Запуск экспериментов: вложенная 10-кратная проверка всех моделей в двух схемах.

Пример:
  python src/run_experiments.py --scope wheat --features A --name wheat_A
  python src/run_experiments.py --quick --name smoke            # быстрая проверка конвейера

Результаты по каждой паре (схема, модель) пишутся сразу в results/<name>/parts/ - при обрыве запуск
можно повторить той же командой: готовые части пропускаются.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys

import pandas as pd

# Предупреждения о сходимости/устаревании в воркерах joblib только засоряют лог (процессы наследуют переменную)
os.environ.setdefault("PYTHONWARNINGS", "ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                      # noqa: E402
from data import build_sample, load_dataset  # noqa: E402
from models import model_zoo            # noqa: E402
from validation import SCHEMES, run_baselines, run_model  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions():
    import numpy, scipy, sklearn
    out = {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pd.__version__,
           "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    for mod in ("xgboost", "lightgbm", "catboost"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "не установлен"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=list(C.CROP_SCOPES), default="wheat")
    ap.add_argument("--features", choices=list(C.FEATURE_SETS), default="A")
    ap.add_argument("--schemes", default=",".join(SCHEMES))
    ap.add_argument("--models", default="all", help="через запятую или all")
    ap.add_argument("--n-iter", type=int, default=15, help="число кандидатов случайного поиска на фолд")
    ap.add_argument("--n-folds", type=int, default=C.N_OUTER_FOLDS)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--name", default=None)
    ap.add_argument("--quick", action="store_true", help="3 фолда, 2 кандидата, только быстрые модели")
    args = ap.parse_args()

    if args.quick:
        args.n_folds, args.n_iter = 3, 2
    name = args.name or f"{args.scope}_{args.features}"
    out_dir = os.path.join(C.RESULTS_DIR, name)
    parts = os.path.join(out_dir, "parts")
    os.makedirs(parts, exist_ok=True)

    df = load_dataset()
    sample = build_sample(df, args.scope, args.features)
    zoo = model_zoo()
    wanted = list(zoo) if args.models == "all" else args.models.split(",")
    if args.quick and args.models == "all":
        wanted = ["Ridge", "ExtraTrees", "HistGradientBoosting"]
    unknown = [m for m in wanted if m not in zoo]
    if unknown:
        raise SystemExit(f"неизвестные модели: {unknown}; доступны: {list(zoo)}")
    schemes = args.schemes.split(",")

    info = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "args": vars(args), "seed": C.SEED, "versions": versions(),
        "data_sha256": sha256(C.DATA_PATH), "n_rows": len(sample.X), "n_features": len(sample.numeric),
        "categorical": sample.categorical, "years": [int(sample.groups.min()), int(sample.groups.max())],
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"Выборка: {len(sample.X)} строк, {len(sample.numeric)} числовых признаков "
          f"(+{sample.categorical}), цель {C.TARGET}; результаты -> {out_dir}", flush=True)

    for scheme in schemes:
        # ориентиры считаются быстро и всегда пересчитываются
        b_fold, b_oof = run_baselines(sample, scheme, args.n_folds)
        b_fold.to_csv(os.path.join(parts, f"{scheme}__baselines_folds.csv"), index=False)
        b_oof.to_csv(os.path.join(parts, f"{scheme}__baselines_oof.csv"), index=False)
        for mname in wanted:
            f_fold = os.path.join(parts, f"{scheme}__{mname}_folds.csv")
            if os.path.exists(f_fold):
                print(f"[{scheme}] {mname}: уже есть, пропуск", flush=True)
                continue
            fold_df, oof_df = run_model(zoo[mname], sample, scheme, args.n_iter, args.n_folds, n_jobs=args.n_jobs)
            oof_df.to_csv(os.path.join(parts, f"{scheme}__{mname}_oof.csv"), index=False)
            fold_df.assign(best_params=fold_df["best_params"].map(json.dumps)).to_csv(f_fold, index=False)
            print(f"[{scheme}] {mname}: RMSE {fold_df.rmse.mean():.1f}±{fold_df.rmse.std():.1f}, "
                  f"R2 {fold_df.r2.mean():.3f}, {fold_df.seconds.sum():.0f} c", flush=True)

    info["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("Готово. Сводка: python src/analysis.py --name " + name)


if __name__ == "__main__":
    main()
