"""
Запуск бэктеста моделей цен: python src/run_prices.py [--seeds 5]

Читает data/producer_prices_monthly.csv, пишет results/prices/:
  forecasts.csv           все прогнозы (ряд, модель, горизонт, точка отсчёта)
  metrics_by_horizon.csv  RMSE/MAE/MAPE по моделям и горизонтам, пул по рядам
  metrics_by_series.csv   то же по рядам
  dm_tests.csv            Диболд-Мариано-HLN против Naive
  run_info.json           параметры запуска и хеш данных
"""

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C      # noqa: E402
import prices as P      # noqa: E402

DATA = os.path.join(C.ROOT, "data", "producer_prices_monthly.csv")
OUT = os.path.join(C.RESULTS_DIR, "prices")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", choices=["base", "extra", "all"], default="base",
                    help="base - шесть базовых моделей (перезапись forecasts.csv); extra - ARIMA, Prophet, LSTM (добавляются к forecasts.csv); all - все девять")
    ap.add_argument("--lstm_seeds", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    wide = P.load_price_series(DATA)
    print(f"ряды ({wide.shape[1]}), месяцев {wide.shape[0]}, заполнено интерполяцией: {wide.attrs['n_filled']}")
    t0 = time.time()
    import pandas as pd
    path_fc = os.path.join(OUT, "forecasts.csv")
    if args.models == "extra":
        fc_old = pd.read_csv(path_fc)
        fc_old = fc_old[~fc_old["model"].isin(P.EXTRA_MODELS)]
        parts = []
        for mod in P.EXTRA_MODELS:
            ns = args.lstm_seeds if mod == "LSTM" else args.seeds
            t1 = time.time()
            parts.append(P.backtest(wide, models=[mod], n_seeds=ns))
            print(f"  {mod}: {time.time() - t1:.0f} с", flush=True)
        fc = pd.concat([fc_old] + parts, ignore_index=True)
    elif args.models == "all":
        fc = P.backtest(wide, models=P.ALL_MODELS, n_seeds=args.seeds)
    else:
        fc = P.backtest(wide, n_seeds=args.seeds)
    print(f"бэктест: {len(fc)} прогнозов, {time.time() - t0:.0f} с")

    fc.to_csv(os.path.join(OUT, "forecasts.csv"), index=False)
    mh = P.add_relative_to_naive(P.error_metrics(fc, by=("model", "h")))
    mh.to_csv(os.path.join(OUT, "metrics_by_horizon.csv"), index=False)
    P.error_metrics(fc, by=("series", "model", "h")).to_csv(os.path.join(OUT, "metrics_by_series.csv"), index=False)
    dm = P.dm_tests(fc)
    dm.to_csv(os.path.join(OUT, "dm_tests.csv"), index=False)

    with open(DATA, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    info = dict(series=list(wide.columns), n_months=int(wide.shape[0]), n_filled=wide.attrs["n_filled"],
                horizons=list(P.HORIZONS), min_train=P.MIN_TRAIN, mlp_seeds=args.seeds, lstm_seeds=args.lstm_seeds,
                models=sorted(fc["model"].unique()),
                data_sha256=digest, seconds=round(time.time() - t0))
    with open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    pd.set_option("display.width", 200)
    print(mh.pivot(index="model", columns="h", values="RMSE_log").round(4))
    print(mh.pivot(index="model", columns="h", values="rel_RMSE_vs_naive").round(3))
    print(dm.round(3).to_string())


if __name__ == "__main__":
    main()
