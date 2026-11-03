"""
Сводка результатов запуска: Таблица 1 задания, сравнение схем проверки, ошибки по годам и областям, графики.

  python src/analysis.py --name wheat_A

Читает results/<name>/parts/*, пишет в results/<name>/: summary.csv, table1.md, table1.csv,
scheme_gap.csv, errors_by_year.csv, errors_by_region.csv, paired_tests.csv, figures/*.png.
Интерпретации здесь нет - только числа; выводы пишутся отдельно по этим файлам.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                          # noqa: E402
from metrics import regression_metrics      # noqa: E402
from models import TABLE1_ROWS              # noqa: E402


def load(name):
    base = os.path.join(C.RESULTS_DIR, name)
    parts = os.path.join(base, "parts")
    folds = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(parts, "*_folds.csv")))], ignore_index=True)
    oof = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(parts, "*_oof.csv")))], ignore_index=True)
    with open(os.path.join(base, "run_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    return base, folds, oof, info


def summarize(folds, oof):
    g = folds.groupby(["scheme", "model"])
    s = g.agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"), r2_mean=("r2", "mean"), r2_std=("r2", "std"),
              mae_mean=("mae", "mean"), n_folds=("fold", "nunique"), seconds=("seconds", "sum")).reset_index()
    pooled = []
    for (scheme, model), d in oof.groupby(["scheme", "model"]):
        m = regression_metrics(d.y_true, d.y_pred)
        pooled.append({"scheme": scheme, "model": model, "rmse_pooled": m["rmse"], "r2_pooled": m["r2"]})
    return s.merge(pd.DataFrame(pooled), on=["scheme", "model"], how="left")


def fmt(m, s, nd=0):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def table1(summary, info):
    n_feat = info["n_features"] + (len(info["categorical"]) and 0)
    note = " (+индикаторы культуры)" if info["categorical"] else ""
    rows = []
    for label, models in TABLE1_ROWS:
        row = {"Algorithm": label, "Number of features": f"{n_feat}{note}", "Number of targets": 1, "k-fold": 10}
        for scheme, col in (("random", "random 10-fold"), ("by_year", "10-fold by year")):
            parts_rmse, parts_r2 = [], []
            for m in models:
                r = summary[(summary.scheme == scheme) & (summary.model == m)]
                if r.empty:
                    parts_rmse.append("—"); parts_r2.append("—")
                else:
                    r = r.iloc[0]
                    parts_rmse.append(fmt(r.rmse_mean, r.rmse_std, 0))
                    parts_r2.append(fmt(r.r2_mean, r.r2_std, 3))
            row[f"RMSE, kg/ha ({col})"] = " / ".join(parts_rmse)
            row[f"R2 ({col})"] = " / ".join(parts_r2)
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def scheme_gap(summary):
    p = summary.pivot(index="model", columns="scheme", values="rmse_mean")
    if {"random", "by_year"} <= set(p.columns):
        p["gap_abs"] = p["by_year"] - p["random"]
        p["gap_pct"] = 100 * p["gap_abs"] / p["random"]
    r2 = summary.pivot(index="model", columns="scheme", values="r2_mean").add_prefix("r2_")
    return p.join(r2).reset_index().sort_values("by_year" if "by_year" in p.columns else p.columns[0])


def errors_by(oof, model, scheme, col):
    d = oof[(oof.model == model) & (oof.scheme == scheme)].copy()
    d["err2"] = (d.y_true - d.y_pred) ** 2
    d["err"] = d.y_pred - d.y_true
    g = d.groupby(col).agg(n=("err", "size"), rmse=("err2", lambda s: float(np.sqrt(s.mean()))),
                           bias=("err", "mean"), mean_yield=("y_true", "mean")).reset_index()
    return g


def paired_tests(folds, scheme):
    """Парные сравнения лучшей модели с остальными по фолдам (Уилкоксон; 10 фолдов - мощность низкая)."""
    from scipy.stats import wilcoxon
    d = folds[folds.scheme == scheme].pivot(index="fold", columns="model", values="rmse")
    models = [m for m in d.columns if not m.startswith("Baseline")]
    best = d[models].mean().idxmin()
    rows = []
    for m in d.columns:
        if m == best:
            continue
        diff = d[m] - d[best]
        try:
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
        except ValueError:
            p = np.nan
        rows.append({"scheme": scheme, "best": best, "other": m, "mean_rmse_diff": float(diff.mean()),
                     "folds_best_wins": int((diff > 0).sum()), "p_wilcoxon": p})
    return pd.DataFrame(rows)


def figures(out_dir, summary, oof, folds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. RMSE по моделям для двух схем
    models = [m for m in summary.model.unique() if not m.startswith("Baseline")]
    order = summary[(summary.scheme == summary.scheme.iloc[0]) & summary.model.isin(models)].sort_values("rmse_mean").model.tolist()
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.38
    for i, (scheme, color) in enumerate((("random", "#2F5496"), ("by_year", "#C55A11"))):
        d = summary[summary.scheme == scheme].set_index("model").reindex(order)
        if d.rmse_mean.notna().any():
            ax.bar(np.arange(len(order)) + (i - 0.5) * w, d.rmse_mean, w, yerr=d.rmse_std, label=scheme, color=color, capsize=2)
    base = summary[(summary.scheme == "by_year") & summary.model.str.startswith("Baseline")]
    for _, r in base.iterrows():
        ax.axhline(r.rmse_mean, ls="--", lw=0.8, color="gray")
        ax.text(len(order) - 0.5, r.rmse_mean, r.model.replace("Baseline: ", ""), fontsize=7, va="bottom", ha="right", color="gray")
    ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_ylabel("RMSE, кг/га"); ax.set_title("RMSE по моделям: случайный 10-fold и 10-fold по годам (пунктир — ориентиры, by_year)")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rmse_by_model.png"), dpi=150); plt.close(fig)

    # 2. предсказание против факта и ошибка по годам для лучшей модели схемы by_year
    for scheme in ("by_year", "random"):
        s = summary[(summary.scheme == scheme) & summary.model.isin(models)]
        if s.empty:
            continue
        best = s.sort_values("rmse_mean").iloc[0].model
        d = oof[(oof.model == best) & (oof.scheme == scheme)]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        axs[0].scatter(d.y_true, d.y_pred, s=6, alpha=0.4)
        lim = [0, max(d.y_true.max(), d.y_pred.max()) * 1.05]
        axs[0].plot(lim, lim, "k--", lw=0.8); axs[0].set_xlim(lim); axs[0].set_ylim(lim)
        axs[0].set_xlabel("Факт, кг/га"); axs[0].set_ylabel("Предсказание, кг/га"); axs[0].set_title(f"{best}, {scheme}")
        e = errors_by(oof, best, scheme, "year")
        axs[1].bar(e.year, e.rmse, color="#2F5496", label="RMSE по году")
        ax2 = axs[1].twinx(); ax2.plot(e.year, e.mean_yield, color="#C55A11", marker="o", ms=3, label="средняя урожайность")
        axs[1].set_xlabel("Год"); axs[1].set_ylabel("RMSE, кг/га"); ax2.set_ylabel("Средняя урожайность, кг/га")
        axs[1].set_title("Ошибка по годам")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"best_model_{scheme}.png"), dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    base, folds, oof, info = load(a.name)
    summary = summarize(folds, oof)
    summary.round(4).to_csv(os.path.join(base, "summary.csv"), index=False)

    t1 = table1(summary, info)
    t1.to_csv(os.path.join(base, "table1.csv"), index=False)
    with open(os.path.join(base, "table1.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(t1) + "\n")
    scheme_gap(summary).round(3).to_csv(os.path.join(base, "scheme_gap.csv"), index=False)

    tests = [paired_tests(folds, s) for s in folds.scheme.unique()]
    pd.concat(tests).round(5).to_csv(os.path.join(base, "paired_tests.csv"), index=False)

    models = [m for m in summary.model.unique() if not m.startswith("Baseline")]
    ey, er = [], []
    for scheme in summary.scheme.unique():
        s = summary[(summary.scheme == scheme) & summary.model.isin(models)]
        best = s.sort_values("rmse_mean").iloc[0].model
        ey.append(errors_by(oof, best, scheme, "year").assign(model=best, scheme=scheme))
        er.append(errors_by(oof, best, scheme, "region").assign(model=best, scheme=scheme))
    pd.concat(ey).round(2).to_csv(os.path.join(base, "errors_by_year.csv"), index=False)
    pd.concat(er).round(2).to_csv(os.path.join(base, "errors_by_region.csv"), index=False)
    if not a.no_figures:
        figures(base, summary, oof, folds)

    print(summary.sort_values(["scheme", "rmse_mean"])[["scheme", "model", "rmse_mean", "rmse_std", "r2_mean", "mae_mean", "rmse_pooled"]]
          .round(3).to_string(index=False))
    print(f"\nФайлы: {base}")


if __name__ == "__main__":
    main()
