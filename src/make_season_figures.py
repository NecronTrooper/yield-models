"""
Рисунки второй статьи (внутрисезонный прогноз, MODIS NDVI) по результатам results/season.

  python src/make_season_figures.py
Файлы: docs/figures/Season_Fig1_horizons_en.png ... Season_Fig4_forecast_en.png (300 dpi, один шрифт и размер 9,
подписи на рисунке только буквами подрисунков; подрисуночные подписи даёт текст статьи).
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                                       # noqa: E402
import season_report as R                                # noqa: E402
from metrics import regression_metrics                   # noqa: E402

BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, MUTED, GRID = "#1a1a19", "#6b6a66", "#e4e3df"
OUT = os.path.join(C.ROOT, "docs", "figures")
FS, PAD = 9, 14
ENS = "Ансамбль: среднее моделей"
BASE = "Baseline: среднее района"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "axes.titlesize": FS, "font.weight": "normal",
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, facecolor="white")
    plt.close(fig)


def panel_letter(ax, ch):
    ax.text(-0.02, 1.06, ch, transform=ax.transAxes, fontsize=FS, va="bottom", ha="right")


def fig_horizons():
    hs = ["jun1", "jul1", "jul15", "aug1"]
    labels = ["1 June", "1 July", "15 July", "1 August"]
    sets = {"Wc": ("Compact weather", ORANGE, "s"), "N": ("NDVI", GREEN, "o"), "WcN": ("Weather + NDVI", BLUE, "^")}
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.5), sharey=True)
    for ax, sc, ch in zip(axes, ["loyo_purged", "forward"], "ab"):
        s = pd.read_csv(os.path.join(R.OUT, f"summary_{sc}.csv"))
        e = s[s.model == ENS]
        base = s[s.model == BASE].rmse.iloc[0]
        lag = e[(e.set == "L")].rmse.iloc[0]
        style(ax)
        ax.axhline(base, color=INK, linestyle="--", linewidth=1)
        ax.axhline(lag, color=GRAY, linestyle=":", linewidth=1.2)
        x = np.arange(len(hs))
        for key, (name, col, mk) in sets.items():
            y = [e[(e.horizon == h) & (e.set == key)].rmse.iloc[0] for h in hs]
            ax.plot(x, y, color=col, marker=mk, linewidth=1.5, markersize=5, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Forecast date", labelpad=PAD * 0.6)
        ax.set_ylim(250, 410)
        ax.text(3.05, base, "district mean", va="bottom", ha="right", color=INK, fontsize=FS)
        ax.text(3.05, lag, "past yields only", va="bottom", ha="right", color=MUTED, fontsize=FS)
        panel_letter(ax, ch)
    axes[0].set_ylabel("Ensemble RMSE, kg/ha", labelpad=PAD)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "Season_Fig1_horizons_en.png")


def pooled(name, scheme, model=ENS):
    oof = R.load_set(name, scheme)
    x = oof[oof.model == model]
    r = regression_metrics(x.y_true, x.y_pred)
    return r["rmse"]


def fig_schemes():
    schemes = [("random", "Random"), ("spatial", "By district"), ("loyo_purged", "Leave-one-year-out\nwith purged years"),
               ("forward", "Forward in time")]
    data = {"N": [pooled("aug1_N", s) for s, _ in schemes], "Wc": [pooled("aug1_Wc", s) for s, _ in schemes]}
    fig, ax = plt.subplots(figsize=(6.7, 3.6))
    style(ax)
    x = np.arange(len(schemes))
    w = 0.36
    b1 = ax.bar(x - w / 2, data["Wc"], w, color=ORANGE, label="Compact weather")
    b2 = ax.bar(x + w / 2, data["N"], w, color=GREEN, label="NDVI")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=FS)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in schemes])
    ax.set_ylabel("Ensemble RMSE, kg/ha (1 August)", labelpad=PAD)
    ax.set_ylim(0, 400)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "Season_Fig2_schemes_en.png")
    return data


def fig_dose():
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.5), sharey=True)
    cols = {"XGBoost": BLUE, "LightGBM": GREEN, "ExtraTrees": ORANGE, "Ridge": GRAY}
    names = {"ExtraTrees": "Extra Trees"}
    for ax, d, ch in zip(axes, ["dose_aug1_Wc", "dose_aug1_N"], "ab"):
        s = pd.read_csv(os.path.join(R.ROOT, d, "dose_summary.csv"))
        style(ax)
        ends = {}
        for m, c in cols.items():
            g = s[s.model == m].sort_values("q")
            rel = (g.rmse / g.rmse.iloc[0] - 1) * 100
            ax.plot(g.q * 100, rel, color=c, marker="o", markersize=4, linewidth=1.5, label=names.get(m, m))
            ends[m] = rel.iloc[-1]
        last = None                                    # подписи концов линий не должны налезать друг на друга
        for m in sorted(ends, key=ends.get, reverse=True):
            y = ends[m] if last is None else min(ends[m], last - 2.4)
            ax.text(103, y, f"{ends[m]:.0f}%", color=cols[m], va="center", fontsize=FS)
            last = y
        ax.set_xlim(-3, 120)
        ax.set_ylim(-32, 2)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Share of other districts of the same year\nin training, %", labelpad=PAD * 0.6)
        panel_letter(ax, ch)
    axes[0].set_ylabel("Change of RMSE relative to q = 0, %", labelpad=PAD)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "Season_Fig3_dose_en.png")


def fig_forecast():
    oof = R.load_set("aug1_N", "loyo_purged")
    e = oof[oof.model == ENS].copy()
    e["err"] = e.y_pred - e.y_true
    by = e.groupby("year").agg(rmse=("err", lambda v: float(np.sqrt((v ** 2).mean()))), mean_y=("y_true", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.5))
    ax = axes[0]
    style(ax, "both")
    ax.scatter(e.y_true, e.y_pred, s=6, color=BLUE, alpha=0.35, linewidths=0)
    lim = [0, 3000]
    ax.plot(lim, lim, linestyle="--", color=MUTED, linewidth=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Observed, kg/ha", labelpad=PAD * 0.6)
    ax.set_ylabel("Ensemble forecast, kg/ha", labelpad=PAD)
    panel_letter(ax, "a")
    ax = axes[1]
    style(ax)
    ax.bar(by.index, by.rmse, color=BLUE, width=0.8, label="Ensemble RMSE")
    ax.plot(by.index, by.mean_y, color=ORANGE, linewidth=1.5, label="Mean yield of the year")
    ax.set_xlabel("Year", labelpad=PAD * 0.6)
    ax.set_ylabel("kg/ha", labelpad=PAD)
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, 2300)
    panel_letter(ax, "b")
    fig.tight_layout()
    save(fig, "Season_Fig4_forecast_en.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_horizons()
    print(fig_schemes())
    fig_dose()
    fig_forecast()
    print("ok")
