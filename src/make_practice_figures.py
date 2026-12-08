"""Рисунки для отчёта по практике: docs/figures/Practice_Fig1..3_ru.png (данные - results/prices, recommender, comparison)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                # noqa: E402

FIG = os.path.join(C.ROOT, "docs", "figures")
COL = {"Naive": "#222222", "SeasonalNaive": "#999999", "AR-OLS": "#0072B2", "Holt": "#E69F00", "Holt-Winters": "#D55E00", "MLP-on-lags": "#009E73", "ARIMA": "#CC79A7", "Prophet": "#56B4E9", "LSTM": "#7A3E9D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def fig1():
    m = pd.read_csv(os.path.join(C.RESULTS_DIR, "prices", "metrics_by_horizon.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for mod, g in m.groupby("model"):
        g = g.sort_values("h")
        ax.plot(g["h"], g["rel_RMSE_vs_naive"], marker="o", label=mod, color=COL[mod], lw=2.4 if mod == "Naive" else 1.8)
    ax.axhline(1.0, color="#222222", lw=0.8, ls=":")
    ax.set_xticks([1, 3, 6, 12])
    ax.set_xlabel("Горизонт прогноза, месяцев")
    ax.set_ylabel("Отношение RMSE к наивному прогнозу")
    ax.legend(frameon=False, ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Practice_Fig1_prices_ru.png"), dpi=200)


def fig2():
    s = pd.read_csv(os.path.join(C.RESULTS_DIR, "recommender", "lp_sensitivity.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (delta, g), c in zip(s.groupby("delta"), ["#56B4E9", "#0072B2", "#D55E00"]):
        g = g.sort_values("sunflower_cap")
        ax.plot(g["sunflower_cap"] * 100, g["rec_vs_prev_pct"], marker="o", color=c, label=f"смещение доли до {int(delta * 100)} п.п. в год")
    ax.set_xlabel("Допустимая доля подсолнечника, % площади")
    ax.set_ylabel("Прирост валовой выручки к структуре\nпрошлого года, %")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Practice_Fig2_lp_sensitivity_ru.png"), dpi=200)


def fig3():
    d = pd.read_csv(os.path.join(C.RESULTS_DIR, "comparison", "yield_vs_price.csv"))
    regs = ["Акмолинская область", "Костанайская область", "Северо-Казахстанская область"]
    short = ["Акмолинская", "Костанайская", "Северо-Казахстанская"]
    y = d[(d["kind"].str.contains("набор B")) & (d["level"] == "район") & (d["period"] == "2005-2025") & (d["model"] == "Baseline: среднее района")]
    p1 = d[(d["kind"].str.startswith("цена")) & (d["model"] == "Naive") & (d["period"].str.contains("6"))]
    vals_y = [float(y[y["unit"] == r]["rel_RMSE_pct"].iloc[0]) for r in regs]
    vals_p = [float(p1[p1["unit"] == r]["rel_RMSE_pct"].iloc[0]) for r in regs]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(3)
    ax.bar([i - 0.2 for i in x], vals_y, 0.4, color="#009E73", label="Урожайность пшеницы, по районам (среднее района как прогноз)")
    ax.bar([i + 0.2 for i in x], vals_p, 0.4, color="#0072B2", label="Цена пшеницы, горизонт 6 месяцев (наивный прогноз)")
    for i, (a, b) in enumerate(zip(vals_y, vals_p)):
        ax.text(i - 0.2, a + 0.5, f"{a:.0f}", ha="center", fontsize=9)
        ax.text(i + 0.2, b + 0.5, f"{b:.0f}", ha="center", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(short)
    ax.set_ylabel("Относительная RMSE, % от среднего значения")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_ylim(0, 48)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Practice_Fig3_yield_vs_price_ru.png"), dpi=200)


def fig1_en():
    m = pd.read_csv(os.path.join(C.RESULTS_DIR, "prices", "metrics_by_horizon.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for mod, g in m.groupby("model"):
        g = g.sort_values("h")
        ax.plot(g["h"], g["rel_RMSE_vs_naive"], marker="o", label=mod, color=COL[mod], lw=2.4 if mod == "Naive" else 1.8)
    ax.axhline(1.0, color="#222222", lw=0.8, ls=":")
    ax.set_xticks([1, 3, 6, 12])
    ax.set_xlabel("Forecast horizon, months")
    ax.set_ylabel("RMSE relative to the naive forecast")
    ax.legend(frameon=False, ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Practice_Fig1_prices_en.png"), dpi=200)


def fig2_en():
    s = pd.read_csv(os.path.join(C.RESULTS_DIR, "recommender", "lp_sensitivity.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (delta, g), c in zip(s.groupby("delta"), ["#56B4E9", "#0072B2", "#D55E00"]):
        g = g.sort_values("sunflower_cap")
        ax.plot(g["sunflower_cap"] * 100, g["rec_vs_prev_pct"], marker="o", color=c, label=f"share shift up to {int(delta * 100)} p.p. per year")
    ax.set_xlabel("Allowed sunflower share, % of area")
    ax.set_ylabel("Gain in gross revenue vs last year's structure, %")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Practice_Fig2_lp_sensitivity_en.png"), dpi=200)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig1_en(); fig2_en()
    print("ok")
