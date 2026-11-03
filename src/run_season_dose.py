"""
Эксперимент «доза-эффект» для внутрисезонных наборов признаков: делает ли NDVI (или погода) проверку по районам
более оптимистичной, то есть сколько выигрывает модель, когда в обучении есть остальные районы проверочного года.

Те же правила, что в validation_study.py (районы года делятся пополам, доля q строк донора, интервалы бутстрепом по годам),
вырезание лет T+1...T+5 включено. Гиперпараметры фиксированы: берутся из фолда с наименьшей внутренней ошибкой
вложенного запуска run_season.py (схема loyo_purged того же набора и горизонта).

  python src/run_season_dose.py --horizon aug1 --sets N,Wc --models Ridge,ExtraTrees,LightGBM,XGBoost
"""

import argparse
import os
import sys
import time

import pandas as pd

os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                                  # noqa: E402
from models import model_zoo                                        # noqa: E402
from run_season import season_sample                                # noqa: E402
from validation_study import Q_LEVELS, dose_summary, frozen_params, run_dose   # noqa: E402


def dose_for(horizon: str, set_name: str, models: list, n_seeds: int, n_jobs: int) -> pd.DataFrame:
    out = os.path.join(C.RESULTS_DIR, "season", f"dose_{horizon}_{set_name}")
    os.makedirs(out, exist_ok=True)
    sample = season_sample(horizon, set_name)
    zoo = model_zoo()
    seeds = [C.SEED + i for i in range(n_seeds)]
    parts = []
    for m in models:
        params = frozen_params(m, run=os.path.join("season", f"{horizon}_{set_name}"), scheme="loyo_purged")
        t0 = time.time()
        parts.append(run_dose(zoo[m], params, sample, Q_LEVELS, True, seeds, n_jobs))
        print(f"[{horizon}_{set_name}] доза {m}: {time.time() - t0:.0f} c", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows.to_csv(os.path.join(out, "dose_rows.csv"), index=False)
    s = dose_summary(rows)
    s.round(3).to_csv(os.path.join(out, "dose_summary.csv"), index=False)
    print(s.round(1).to_string(index=False), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", default="aug1")
    ap.add_argument("--sets", default="N,Wc")
    ap.add_argument("--models", default="Ridge,ExtraTrees,LightGBM,XGBoost")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=6)
    a = ap.parse_args()
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    for s in a.sets.split(","):
        dose_for(a.horizon, s, a.models.split(","), a.n_seeds, a.n_jobs)


if __name__ == "__main__":
    main()
