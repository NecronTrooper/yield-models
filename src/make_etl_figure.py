"""
Схема ETL-конвейера (рис. 1 статьи) на английском языке. Показаны только ветки, нужные для исследования урожайности
(цены и данные Зернового союза в статье не используются и на схему не вынесены).
Требования журнала: 300 dpi, один размер шрифта на рисунке, без жирного и курсива.

  python src/make_etl_figure.py     ->  docs/figures/Fig1_ETL_pipeline_en.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import config as C

FS = 6.4
INK, MUTED = "#1a1a19", "#6b6a66"
STAT, CLIM, CLEAN, OUT_C = "#e1d5e7", "#ffe6cc", "#dae8fc", "#d5e8d4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "font.weight": "normal"})
ROWS = [
    (STAT, "stat.gov.kz", "yield, area, production", "xls / xlsx", "05 parse tables, check units", "district rows (6067)"),
    (STAT, "FAOSTAT", "national statistics", "zip", "01 filter: Kazakhstan", "national series"),
    (CLIM, "ERA5-Land", "climate (Copernicus)", "NetCDF", "03 grain belt features", "13 district features, 0.2 deg"),
    (CLIM, "SoilGrids 2.0", "soil (REST API)", "JSON", "04 grid soil features", "14 district soil features"),
    (CLIM, "OpenStreetMap", "geocoder (Nominatim)", "JSON", "12 district coordinates", "bounding-box check"),
]


def main():
    fig, ax = plt.subplots(figsize=(6.7, 4.5))
    ax.set_xlim(-0.3, 17.3)
    ax.set_ylim(4.9, 10.9)
    ax.axis("off")
    cx = {"src": (0.0, 3.9), "raw": (4.3, 1.8), "cln": (6.3, 5.4), "out": (12.3, 4.9)}
    heads = [("src", "#e6e6e6", "Sources"), ("raw", "#fff2cc", "Raw files"), ("cln", "#dae8fc", "Cleaned tables"),
             ("out", "#d5e8d4", "Analytical datasets")]
    for k, fc, txt in heads:
        x, w = cx[k]
        ax.add_patch(FancyBboxPatch((x, 10.0), w, 0.7, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec="#555555", lw=0.8))
        ax.text(x + w / 2, 10.35, txt, ha="center", va="center", color=INK)
    h, gap, top = 0.78, 0.18, 9.8
    ys = []
    for i, (col, name, desc, fmt, p1, p2) in enumerate(ROWS):
        y = top - (i + 1) * h - i * gap
        ys.append(y)
        for k in ("src", "raw", "cln"):
            x, w = cx[k]
            fc = {"src": col, "raw": "#fffbe6", "cln": CLEAN}[k]
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#555555", lw=0.8))
        ax.text(0.14, y + h * 0.70, name, va="center", color=INK)
        ax.text(0.14, y + h * 0.28, desc, va="center", color=INK)
        ax.text(4.42, y + h / 2, fmt, va="center", color=INK)
        ax.text(6.42, y + h * 0.70, p1, va="center", ha="left", color=INK)
        ax.text(6.42, y + h * 0.28, p2, va="center", ha="left", color=INK)
        ax.annotate("", xy=(4.3, y + h / 2), xytext=(3.9, y + h / 2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
        ax.annotate("", xy=(6.3, y + h / 2), xytext=(5.9, y + h / 2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))

    ox, ow = cx["out"]
    # блок 06 напротив строк stat.gov.kz и FAOSTAT, блок 15 напротив ERA5-Land, SoilGrids и OpenStreetMap
    y06, h06 = ys[1], ys[0] + h - ys[1]
    ax.add_patch(FancyBboxPatch((ox, y06), ow, h06, boxstyle="round,pad=0.02,rounding_size=0.1", fc=OUT_C, ec="#555555", lw=0.8))
    for k, txt in enumerate(["06 merge: master_dataset", "oblast level, 382 x 59", "lags, rolling means"]):
        ax.text(ox + 0.15, y06 + h06 - 0.40 - k * 0.42, txt, va="center", color=INK)
    y15, h15 = ys[4], ys[2] + h - ys[4]
    ax.add_patch(FancyBboxPatch((ox, y15), ow, h15, boxstyle="round,pad=0.02,rounding_size=0.1", fc=OUT_C, ec=INK, lw=1.6))
    txts = ["15 merge: district master", "district x crop x year", "5681 rows x 97 columns", "district climate and soil,",
            "lags, target cleaning,", "quality flags"]
    for k, txt in enumerate(txts):
        ax.text(ox + 0.15, y15 + h15 - 0.38 - k * 0.38, txt, va="center", color=INK)

    arrow = dict(arrowstyle="-|>", color=MUTED, lw=0.8)
    xr = cx["cln"][0] + cx["cln"][1]
    for i in (0, 1):                                   # урожайность областей и страны -> 06
        ax.annotate("", xy=(ox, ys[i] + h / 2), xytext=(xr, ys[i] + h / 2), arrowprops=arrow)
    for i in (2, 3, 4):                                # климат, почва, координаты -> 15
        ax.annotate("", xy=(ox, ys[i] + h / 2), xytext=(xr, ys[i] + h / 2), arrowprops=arrow)
    # районная урожайность (05) -> 15: обход по свободному коридору между столбцами
    xc, y_s, y_t = 12.0, ys[0] + 0.15, y15 + h15 - 0.25
    ax.plot([xr, xc, xc], [y_s, y_s, y_t], color=MUTED, lw=0.8, solid_capstyle="butt")
    ax.annotate("", xy=(ox, y_t), xytext=(xc, y_t), arrowprops=arrow)

    out = os.path.join(C.ROOT, "docs", "figures", "Fig1_ETL_pipeline_en.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print("готово:", out)


if __name__ == "__main__":
    main()
