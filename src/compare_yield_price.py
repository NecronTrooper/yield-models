"""
Сопоставление точности прогнозов урожайности и цен пшеницы на уровне района и области (неделя 5 плана практики).

Мера, одинаковая для обоих прогнозов: относительная RMSE = RMSE / среднее фактическое значение, % (для урожайности по районам и по областям;
для цены по рядам областей). Урожайность: проверка «вперёд» (results/wheat_forward_A, wheat_forward_B), годы теста 2005-2025 и 2023-2025
(последние три совпадают с периодом, на котором есть цены). Цена: бэктест results/prices, горизонт 6 месяцев (апрель -> октябрь, уровень цены
в период уборки) и 1 месяц.
Результат: results/comparison/yield_vs_price.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C   # noqa: E402

OUT = os.path.join(C.RESULTS_DIR, "comparison")


def rel_rmse(y, p):
    return 100 * float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)) / np.mean(y))


def yield_rows():
    rows = []
    for tag, folder in (("A (факт. погода)", "wheat_forward_A"), ("B (к посеву)", "wheat_forward_B")):
        o = pd.read_csv(os.path.join(C.RESULTS_DIR, folder, "oof_all.csv"))
        o = o[o["crop"].astype(str).str.contains("Пшен") | (o["crop"].astype(str) == "wheat")] if o["crop"].nunique() > 1 else o
        for period, yrs in (("2005-2025", range(2005, 2026)), ("2023-2025", range(2023, 2026))):
            d = o[o["test_year"].isin(list(yrs))]
            for model, g in d.groupby("model"):
                for reg, gr in list(g.groupby("region")) + [("все три области", g)]:
                    rows.append(dict(kind=f"урожайность, набор {tag}", level="район", unit=reg, model=model, period=period,
                                     n=len(gr), rel_RMSE_pct=rel_rmse(gr["y_true"], gr["y_pred"])))
                    ob = gr.groupby(["region", "test_year"])[["y_true", "y_pred"]].mean()
                    rows.append(dict(kind=f"урожайность, набор {tag}", level="область (среднее по районам)", unit=reg, model=model,
                                     period=period, n=len(ob), rel_RMSE_pct=rel_rmse(ob["y_true"], ob["y_pred"])))
    return pd.DataFrame(rows)


def price_rows():
    f = pd.read_csv(os.path.join(C.RESULTS_DIR, "prices", "forecasts.csv"))
    f = f[f["series"].str.startswith("Пшеница|")]
    rows = []
    for (model, h, s), g in f.groupby(["model", "h", "series"]):
        if h not in (1, 6):
            continue
        reg = s.split("|", 1)[1]
        rows.append(dict(kind="цена пшеницы (stat.gov.kz)", level="область", unit=reg, model=model, period=f"бэктест, горизонт {h} мес.",
                         n=len(g), rel_RMSE_pct=rel_rmse(g["y_true"], g["y_pred"])))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.concat([yield_rows(), price_rows()], ignore_index=True)
    df.to_csv(os.path.join(OUT, "yield_vs_price.csv"), index=False)
    pd.set_option("display.width", 200)
    y = df[(df["kind"].str.startswith("урожайность")) & (df["unit"] != "все три области")]
    best = y.sort_values("rel_RMSE_pct").groupby(["kind", "level", "unit", "period"]).first().reset_index()
    print(best[["kind", "level", "unit", "period", "model", "rel_RMSE_pct"]].round(1).to_string())
    p = df[df["kind"].str.startswith("цена")]
    print(p[p["model"].isin(["Naive", "AR-OLS"])].sort_values(["period", "unit", "model"])[["unit", "model", "period", "rel_RMSE_pct"]].round(1).to_string())


if __name__ == "__main__":
    main()
