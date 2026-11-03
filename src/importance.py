"""
Важность признаков (перестановочная) для уже оценённых моделей.

Для каждого внешнего фолда модель заново обучается на обучающей части с гиперпараметрами, выбранными
вложенным поиском в этом же фолде (parts/*_folds.csv, столбец best_params): повторный поиск не нужен и
оценка остаётся честной. Затем на ПРОВЕРОЧНОЙ части одного фолда перемешивается признак (или целый блок
признаков одной и той же перестановкой строк), и измеряется рост RMSE. Усреднение по фолдам.

  python src/importance.py --run wheat_A --scheme by_year --models ExtraTrees,LightGBM,CatBoost
Файлы: importance_features_<схема>.csv, importance_blocks_<схема>.csv, figures/importance_*.png
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                    # noqa: E402
from data import block_of, build_sample, load_dataset  # noqa: E402
from metrics import regression_metrics                # noqa: E402
from models import build_pipeline, model_zoo          # noqa: E402
from validation import outer_splits                   # noqa: E402


def permuted_rmse(pipe, X, y, cols, rng, n_repeats):
    """RMSE на X при одновременном перемешивании столбцов cols (одна перестановка строк)."""
    out = []
    for _ in range(n_repeats):
        Xp = X.copy()
        idx = rng.permutation(len(Xp))
        Xp[cols] = Xp[cols].values[idx]
        out.append(regression_metrics(y, pipe.predict(Xp))["rmse"])
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="wheat_A")
    ap.add_argument("--scope", default="wheat")
    ap.add_argument("--features", default="A")
    ap.add_argument("--scheme", default="by_year")
    ap.add_argument("--models", default="ExtraTrees,LightGBM,CatBoost")
    ap.add_argument("--n-repeats", type=int, default=5)
    a = ap.parse_args()

    out = os.path.join(C.RESULTS_DIR, a.run)
    sample = build_sample(load_dataset(), a.scope, a.features)
    splits = outer_splits(a.scheme, len(sample.X), sample.groups)
    zoo = model_zoo()
    feats = sample.numeric + sample.categorical
    blocks = {}
    for f in feats:
        blocks.setdefault(block_of(f), []).append(f)

    feat_rows, block_rows = [], []
    for m in a.models.split(","):
        folds = pd.read_csv(os.path.join(out, "parts", f"{a.scheme}__{m}_folds.csv")).sort_values("fold")
        for k, (tr, te) in enumerate(splits):
            params = json.loads(folds.loc[folds.fold == k, "best_params"].iloc[0])
            pipe = build_pipeline(zoo[m], sample.numeric, sample.categorical, C.SEED, 4)
            pipe.set_params(**{f"model__{kk}": v for kk, v in params.items()})
            pipe.fit(sample.X.iloc[tr], sample.y.iloc[tr])
            Xte, yte = sample.X.iloc[te].reset_index(drop=True), sample.y.iloc[te].values
            base = regression_metrics(yte, pipe.predict(Xte))["rmse"]
            rng = np.random.default_rng(C.SEED + k)
            for f in feats:
                feat_rows.append({"model": m, "fold": k, "feature": f, "block": block_of(f),
                                  "delta_rmse": permuted_rmse(pipe, Xte, yte, [f], rng, a.n_repeats) - base})
            for b, cols in blocks.items():
                block_rows.append({"model": m, "fold": k, "block": b, "n_features": len(cols),
                                   "delta_rmse": permuted_rmse(pipe, Xte, yte, cols, rng, a.n_repeats) - base})
            print(f"{m} fold {k}: базовая RMSE {base:.1f}", flush=True)

    fi = pd.DataFrame(feat_rows)
    fa = (fi.groupby(["model", "feature", "block"]).delta_rmse.agg(["mean", "std"]).reset_index()
          .rename(columns={"mean": "delta_rmse_mean", "std": "delta_rmse_std"}))
    fa.round(3).sort_values(["model", "delta_rmse_mean"], ascending=[True, False]).to_csv(
        os.path.join(out, f"importance_features_{a.scheme}.csv"), index=False)
    bi = pd.DataFrame(block_rows)
    ba = (bi.groupby(["model", "block", "n_features"]).delta_rmse.agg(["mean", "std"]).reset_index()
          .rename(columns={"mean": "delta_rmse_mean", "std": "delta_rmse_std"}))
    ba.round(3).sort_values(["model", "delta_rmse_mean"], ascending=[True, False]).to_csv(
        os.path.join(out, f"importance_blocks_{a.scheme}.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    models = a.models.split(",")
    fig, axs = plt.subplots(1, len(models), figsize=(5.2 * len(models), 6), sharex=False)
    axs = np.atleast_1d(axs)
    colors = {"climate": "#2F5496", "soil": "#7F6000", "lags": "#C55A11", "coords": "#548235", "crop": "#7030A0"}
    for ax, m in zip(axs, models):
        d = fa[fa.model == m].sort_values("delta_rmse_mean", ascending=False).head(15).iloc[::-1]
        ax.barh(d.feature, d.delta_rmse_mean, xerr=d.delta_rmse_std, color=[colors.get(b, "gray") for b in d.block])
        ax.set_title(f"{m} ({a.scheme})"); ax.set_xlabel("Рост RMSE при перемешивании, кг/га")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", f"importance_features_{a.scheme}.png"), dpi=150)
    fig, ax = plt.subplots(figsize=(7, 4))
    piv = ba.pivot(index="block", columns="model", values="delta_rmse_mean").loc[:, models]
    piv.sort_values(models[0], ascending=False).plot.bar(ax=ax)
    ax.set_ylabel("Рост RMSE при перемешивании блока, кг/га"); ax.set_title(f"Важность блоков признаков ({a.scheme})")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", f"importance_blocks_{a.scheme}.png"), dpi=150)
    print(ba.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
