"""
Рисунки для статьи по результатам исследования 35 фолдов (wheat_study35) и «доза-эффект» (wheat_dose).

  FIG_LANG=en python src/make_study_figures.py      (по умолчанию ru; английские файлы получают суффикс _en)
Файлы: docs/figures/Fig2_schemes*.png, Fig3_dose*.png, Fig5_forecast*.png, ../Graphical_abstract.png (только en).

Требования журнала (EEJET): не менее 300 dpi; все надписи одним шрифтом и одним размером, не жирные и не курсивные;
названия осей отстоят от шкал не менее чем на 0,5 см; подрисуночная подпись в тексте статьи, на рисунке только буквы
подрисунков (a, b). Палитра: слоты 1-3 эталонной палитры (синий, оранжевый, зелёный), проверена validate_palette.js.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1a1a19", "#6b6a66", "#e4e3df"
OUT = os.path.join(C.ROOT, "docs", "figures")
LANG = os.environ.get("FIG_LANG", "ru")
SFX = "" if LANG == "ru" else "_en"
FS = 9                      # единый размер шрифта на всех рисунках
PAD = 14                    # отступ названия оси от шкалы, пт (около 0,5 см)
TXT = {
    "ru": {"random": "Случайная", "spatial": "По районам", "loyo": "Исключение года", "purged": "То же с вырезанием лет",
           "baseline": "ориентир:\nсреднее по району", "x_rmse": "RMSE, кг/га (по всем предсказаниям, 35 фолдов)", "ens": "Ансамбль",
           "dose_x": "Доля остальных районов того же года в обучении, %", "dose_y": "RMSE, кг/га", "dose_note": "q = 0: 340-344 кг/га у всех трёх моделей",
           "ideal": "идеал", "fact": "Факт, кг/га", "pred": "Прогноз ансамбля, кг/га", "year": "Год", "kgha": "кг/га",
           "l_rmse": "RMSE ансамбля", "l_yield": "Средняя урожайность года", "ga_l": "Случайная проверка", "ga_r": "Исключение года",
           "ga_y": "RMSE, кг/га", "ga_b": "ориентир: среднее по району", "ga_x": "Районы того же года в обучении, %"},
    "en": {"random": "Random", "spatial": "By district", "loyo": "Leave-one-year-out", "purged": "Same with purged years",
           "baseline": "benchmark:\ndistrict mean", "x_rmse": "RMSE, kg/ha (all predictions, 35 folds)", "ens": "Ensemble",
           "dose_x": "Share of other districts of the same year in training, %", "dose_y": "RMSE, kg/ha", "dose_note": "q = 0: 340-344 kg/ha for all three models",
           "ideal": "ideal", "fact": "Observed, kg/ha", "pred": "Ensemble forecast, kg/ha", "year": "Year", "kgha": "kg/ha",
           "l_rmse": "Ensemble RMSE", "l_yield": "Mean yield of the year", "ga_l": "Random validation", "ga_r": "Leave-one-year-out",
           "ga_y": "RMSE, kg/ha", "ga_b": "benchmark: district mean", "ga_x": "Same-year districts in training, %"},
}[LANG]
MODELS = ["Ridge", "KNN", "SVR", "MLP", "ExtraTrees", "LightGBM", "XGBoost"]
ENS = "Ансамбль: среднее моделей"
NAMES = {"ExtraTrees": "Extra Trees", ENS: TXT["ens"]}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "axes.titlesize": FS, "font.weight": "normal",
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, facecolor="white")
    plt.close(fig)


def fig_schemes():
    s = pd.read_csv(os.path.join(C.RESULTS_DIR, "wheat_study35", "summary.csv"))
    p = s.pivot(index="model", columns="scheme", values="rmse_pooled")
    base = p.loc["Baseline: среднее района", "loyo"]
    order = [ENS] + [m for m in p.loc[MODELS].sort_values("loyo").index]
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    style(ax)
    y = np.arange(len(order))[::-1]
    spec = [("random", TXT["random"], ORANGE, True), ("spatial", TXT["spatial"], ORANGE, False),
            ("loyo", TXT["loyo"], BLUE, True), ("loyo_purged", TXT["purged"], BLUE, False)]
    for key, label, col, filled in spec:
        ax.scatter(p.loc[order, key].values, y, s=40, marker="o", facecolor=col if filled else "white",
                   edgecolor=col, linewidth=1.5, label=label, zorder=3)
    ax.axvline(base, color=MUTED, linestyle="--", linewidth=1.0, zorder=1)
    ax.text(base + 3, y[-1], TXT["baseline"], color=MUTED, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(m, m) for m in order])
    ax.set_xlabel(TXT["x_rmse"], labelpad=PAD)
    ax.set_xlim(185, 440)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.20), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout()
    save(fig, f"Fig2_schemes{SFX}.png")


def fig_dose():
    d = pd.read_csv(os.path.join(C.RESULTS_DIR, "wheat_dose", "dose_summary.csv"))
    d = d[d.purge == True]
    cols = {"Ridge": BLUE, "ExtraTrees": ORANGE, "LightGBM": GREEN}
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    style(ax, "y")
    for m, c in cols.items():
        g = d[d.model == m].sort_values("q")
        ax.plot(g.q.values * 100, g.rmse, color=c, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.2)
        ax.text(102, g.rmse.iloc[-1], f"{NAMES.get(m, m)}  {g.rmse.iloc[-1]:.0f}", va="center")
    ax.text(0, 354, TXT["dose_note"], color=MUTED, ha="left")
    ax.set_xlim(-8, 140)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(TXT["dose_x"], labelpad=PAD)
    ax.set_ylabel(TXT["dose_y"], labelpad=PAD)
    ax.set_ylim(200, 380)
    fig.tight_layout()
    save(fig, f"Fig3_dose{SFX}.png")


def fig_forecast():
    base = os.path.join(C.RESULTS_DIR, "wheat_study35", "parts")
    P = {m: pd.read_csv(os.path.join(base, f"loyo__{m}_oof.csv")) for m in MODELS}
    ref = P["Ridge"]
    pred = np.mean([P[m].y_pred.values for m in MODELS], axis=0)
    e = ref[["year", "y_true"]].assign(pred=pred)
    e["err"] = e.pred - e.y_true
    yr = e.groupby("year").agg(rmse=("err", lambda x: float(np.sqrt((x ** 2).mean()))), fact=("y_true", "mean"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    style(a1, "both")
    a1.scatter(e.y_true, e.pred, s=6, color=BLUE, alpha=0.35, linewidth=0)
    lim = [0, 2800]
    a1.plot(lim, lim, color=MUTED, linestyle="--", linewidth=1)
    a1.text(2750, 1950, TXT["ideal"], color=MUTED, ha="right", va="top")
    a1.set_xlim(lim)
    a1.set_ylim(lim)
    a1.set_xlabel(TXT["fact"], labelpad=PAD)
    a1.set_ylabel(TXT["pred"], labelpad=PAD)
    a1.text(-0.30, 1.04, "a", transform=a1.transAxes)
    style(a2, "y")
    a2.bar(yr.index, yr.rmse, color=BLUE, width=0.75, label=TXT["l_rmse"])
    a2.plot(yr.index, yr.fact, color=ORANGE, linewidth=2, label=TXT["l_yield"])
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    a2.set_xlabel(TXT["year"], labelpad=PAD)
    a2.set_ylabel(TXT["kgha"], labelpad=PAD)
    a2.text(-0.30, 1.04, "b", transform=a2.transAxes)
    fig.tight_layout()
    save(fig, f"Fig5_forecast{SFX}.png")


def fig_graphical_abstract():
    """Графическая аннотация (отдельный файл): одна и та же модель при разных схемах проверки и механизм расхождения."""
    s = pd.read_csv(os.path.join(C.RESULTS_DIR, "wheat_study35", "summary.csv"))
    p = s.pivot(index="model", columns="scheme", values="rmse_pooled")
    d = pd.read_csv(os.path.join(C.RESULTS_DIR, "wheat_dose", "dose_summary.csv"))
    d = d[d.purge == True]
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [1, 1.1]})
    models = ["LightGBM", "ExtraTrees", "Ridge"]
    x = np.arange(len(models))
    w = 0.36
    style(a, "y")
    a.bar(x - w / 2, [p.loc[m, "random"] for m in models], w, color=ORANGE, label=TXT["ga_l"])
    a.bar(x + w / 2, [p.loc[m, "loyo"] for m in models], w, color=BLUE, label=TXT["ga_r"])
    a.axhline(p.loc["Baseline: среднее района", "loyo"], color=MUTED, linestyle="--", linewidth=1.5)
    a.text(2.55, p.loc["Baseline: среднее района", "loyo"] + 16, TXT["ga_b"], color=MUTED, ha="right")
    a.set_xticks(x)
    a.set_xticklabels([NAMES.get(m, m) for m in models])
    a.set_ylabel(TXT["ga_y"], labelpad=PAD)
    a.set_ylim(0, 470)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=1, frameon=False)
    style(b, "y")
    cols = {"Ridge": BLUE, "ExtraTrees": ORANGE, "LightGBM": GREEN}
    for m, c in cols.items():
        g = d[d.model == m].sort_values("q")
        b.plot(g.q.values * 100, g.rmse, color=c, linewidth=3, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        b.text(103, g.rmse.iloc[-1], NAMES.get(m, m), va="center")
    b.set_xlim(-8, 160)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_xlabel(TXT["ga_x"], labelpad=PAD)
    b.set_ylabel(TXT["ga_y"], labelpad=PAD)
    b.set_ylim(200, 380)
    fig.tight_layout()
    fig.savefig(os.path.join(C.ROOT, "docs", "Graphical_abstract.png"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_schemes()
    fig_dose()
    fig_forecast()
    if LANG == "en":
        fig_graphical_abstract()
    print("готово:", OUT)
