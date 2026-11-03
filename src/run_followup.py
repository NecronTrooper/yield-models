"""
Продолжение внутрисезонного исследования после основного плана: случайная проверка и проверка по районам на 1 августа
для наборов N и Wc, затем эксперимент «доза-эффект». Все этапы возобновляемы (готовые части пропускаются).

  python src/run_followup.py
"""

import os
import sys

os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_season import MODELS, run_one                    # noqa: E402
from run_season_dose import dose_for                      # noqa: E402


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    models = MODELS.split(",")
    for set_name in ("N", "Wc"):
        run_one("aug1", set_name, ["random", "spatial"], models, 15, 6)
    for set_name in ("N", "Wc"):
        dose_for("aug1", set_name, ["Ridge", "ExtraTrees", "LightGBM", "XGBoost"], 3, 6)
    print("СЛЕДУЮЩИЙ ЭТАП ЗАВЕРШЁН: random/spatial и доза-эффект", flush=True)


if __name__ == "__main__":
    main()
