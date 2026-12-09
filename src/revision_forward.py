"""
Проверки чувствительности для прогноза «вперёд по времени» (доработка статьи о схемах проверки).

Запускает forward.py на изменённой копии выборки; замороженный датасет не меняется.

  python src/revision_forward.py --variant base           --features B --name rev1_forward_B
  python src/revision_forward.py --variant with_suspect   --features A --name rev1_forward_A_suspect
  python src/revision_forward.py --variant era5 --era5 results/rev1_inputs/era5_features_w01.csv \
         --features A --name rev1_forward_A_w01

Варианты:
  base          - выборка как в основной работе;
  with_suspect  - строки с подозрительной посевной площадью возвращены в выборку;
  era5          - климатические признаки заменены на посчитанные с другим окном вокруг райцентра.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C          # noqa: E402
import forward              # noqa: E402

MODELS = "Ridge,KNN,SVR,MLP,ExtraTrees,LightGBM,XGBoost"
KEYS = ["region", "district_key", "year"]


def make_dataset(variant: str, era5_path: str = None) -> pd.DataFrame:
    df = pd.read_csv(C.DATA_PATH)
    if variant == "with_suspect":
        df["area_suspect"] = 0
    elif variant == "era5":
        feats = pd.read_csv(era5_path)[KEYS + C.CLIMATE]
        n = len(df)
        df = df.drop(columns=C.CLIMATE).merge(feats, on=KEYS, how="left", validate="many_to_one")
        assert len(df) == n
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["base", "with_suspect", "era5"], required=True)
    ap.add_argument("--era5", default=None)
    ap.add_argument("--features", choices=["A", "B"], default="A")
    ap.add_argument("--name", required=True)
    ap.add_argument("--models", default=MODELS)
    a = ap.parse_args()

    df = make_dataset(a.variant, a.era5)
    forward.load_dataset = lambda: df
    sys.argv = ["forward.py", "--scope", "wheat", "--features", a.features, "--name", a.name, "--models", a.models]
    forward.main()


if __name__ == "__main__":
    main()
