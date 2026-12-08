"""
Оценка рекомендательного модуля: python src/run_recommender.py

Часть A. Проверка холодного старта CF: для каждой наблюдаемой пары (район, культура, год Y = 2010..2025) собственная история пары
скрывается, урожайность Y предсказывается по похожим районам; сравнение с ориентирами (среднее по культуре, среднее по области и культуре).
Часть B. Ретроспективная проверка LP на сезонах 2023-2025 (годы с ценами stat.gov.kz): рекомендованная по данным к посеву структура
посева сравнивается по фактической выручке с фактической структурой, структурой прошлого года и «оракулом» (LP с фактическими
урожайностью и ценой при тех же ограничениях). Чувствительность к порогам севооборота и DELTA.

Результаты: results/recommender/{cf_cold_start.csv, cf_metrics.csv, lp_decisions.csv, lp_summary.csv, lp_sensitivity.csv, run_info.json}
"""

import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C                   # noqa: E402
import recommender as R              # noqa: E402

OUT = os.path.join(C.RESULTS_DIR, "recommender")
PRICES = os.path.join(C.ROOT, "data", "producer_prices_monthly.csv")
SEASONS = (2023, 2024, 2025)
CF_YEARS = range(2010, 2026)
SEED = 42


# ------------------------------------------------------------------ часть A

def run_cf(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cache = {}
    for Y in CF_YEARS:
        obs = panel[panel["year"] == Y]
        for r in obs.itertuples():
            cf = R.cf_expected_yield(panel, r.unit, r.crop, Y, mask_own=True, cache=cache)
            if not np.isfinite(cf["yield_kgha"]):
                continue
            hist = panel[(panel["year"] < Y) & (panel["year"] >= Y - R.HIST_WINDOW) & (panel["crop"] == r.crop)]
            oblast = hist[(hist["region"] == r.region) & (hist["unit"] != r.unit)].groupby("year")["yield_kgha"].mean().mean()
            own = hist[hist["unit"] == r.unit]["yield_kgha"]
            rows.append(dict(year=Y, unit=r.unit, region=r.region, crop=r.crop, y_true=r.yield_kgha,
                             cf=cf["yield_kgha"], cf_mode=cf["mode"], n_neighbors=cf["n_neighbors"],
                             crop_mean=R.crop_level(panel[~((panel["unit"] == r.unit) & (panel["crop"] == r.crop))], r.crop, Y), oblast_crop_mean=oblast,
                             own_history_mean=float(own.mean()) if len(own) >= R.MIN_OBS else np.nan))
    return pd.DataFrame(rows)


def cf_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (crop, mode), g in list(df.groupby(["crop", "cf_mode"])) + [((c, "all"), g) for c, g in df.groupby("crop")]:
        g = g.dropna(subset=["oblast_crop_mean"])
        row = dict(crop=crop, mode=mode, n=len(g))
        for name in ("cf", "crop_mean", "oblast_crop_mean"):
            row[f"RMSE_{name}"] = float(np.sqrt(np.mean((g[name] - g["y_true"]) ** 2)))
        h = g.dropna(subset=["own_history_mean"])
        row["n_with_own_history"] = len(h)
        row["RMSE_own_history_mean"] = float(np.sqrt(np.mean((h["own_history_mean"] - h["y_true"]) ** 2))) if len(h) else np.nan
        row["cf_better_than_oblast_share"] = float(np.mean(np.abs(g["cf"] - g["y_true"]) < np.abs(g["oblast_crop_mean"] - g["y_true"])))
        row["rel_RMSE_cf_vs_oblast"] = row["RMSE_cf"] / row["RMSE_oblast_crop_mean"]
        if mode == "all":
            # по годам: в скольких годах MSE CF ниже MSE ориентира «область-культура»; знаковый критерий (двусторонний, точный)
            from scipy.stats import binomtest
            per = g.assign(se_cf=(g["cf"] - g["y_true"]) ** 2, se_ob=(g["oblast_crop_mean"] - g["y_true"]) ** 2).groupby("year")[["se_cf", "se_ob"]].mean()
            better = int((per["se_cf"] < per["se_ob"]).sum())
            row["years_total"], row["years_cf_better"] = len(per), better
            row["sign_test_p"] = float(binomtest(better, len(per), 0.5).pvalue)
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ часть B

def realized_yield(panel, unit, region, crop, Y):
    r = panel[(panel["unit"] == unit) & (panel["crop"] == crop) & (panel["year"] == Y)]
    if len(r):
        return float(r["yield_kgha"].iloc[0]), "own"
    o = panel[(panel["region"] == region) & (panel["crop"] == crop) & (panel["year"] == Y)]
    return (float(o["yield_kgha"].mean()), "oblast") if len(o) else (np.nan, "none")


def shares(panel, unit, Y):
    a = panel[(panel["unit"] == unit) & (panel["year"] == Y)].groupby("crop")["area_ha"].sum()
    if a.sum() <= 0:
        return None
    return {c: float(a.get(c, 0.0) / a.sum()) for c in R.CROPS}


def evaluate_unit(panel, prices, unit, region, Y, caps, delta, use_cf, cache):
    act, prev = shares(panel, unit, Y), shares(panel, unit, Y - 1)
    if act is None or prev is None:
        return None
    area = float(panel[(panel["unit"] == unit) & (panel["year"] == Y)]["area_ha"].sum())
    exp_rev, real_rev, flags = {}, {}, {}
    for c in R.CROPS:
        p_sow, p_src = R.price_at_sowing(prices, region, c, Y)
        p_har, h_src = R.price_at_harvest(prices, region, c, Y)
        y_real, y_src = realized_yield(panel, unit, region, c, Y)
        y_exp = R.own_expected_yield(panel, unit, c, Y)
        src = "own"
        if not np.isfinite(y_exp) and use_cf:
            y_exp = R.cf_expected_yield(panel, unit, c, Y, mask_own=False, cache=cache)["yield_kgha"]
            src = "cf"
        if np.isfinite(y_exp) and np.isfinite(p_sow):
            exp_rev[c] = R.revenue_per_ha(y_exp, p_sow)
        if np.isfinite(y_real) and np.isfinite(p_har):
            real_rev[c] = R.revenue_per_ha(y_real, p_har)
        flags[c] = f"{src}/{y_src}/{p_src}/{h_src}"
    if not all(c in real_rev for c in R.CROPS if act[c] > 0 or prev[c] > 0) or not exp_rev:
        return None
    # культуры, которых нет в задаче, не могут получить площадь; их фактическая доля сохраняется вне LP, чтобы сравнение было честным
    in_lp = [c for c in R.CROPS if c in exp_rev]
    fixed = {c: prev[c] for c in R.CROPS if c not in in_lp}
    free = 1.0 - sum(fixed.values())
    if free <= 1e-9 or not in_lp:
        return None
    prev_free = {c: prev[c] / free for c in in_lp}
    rec_free = R.solve_lp({c: exp_rev[c] for c in in_lp}, prev_free, caps, delta)
    rec = {c: rec_free.get(c, 0.0) * free for c in in_lp}
    rec.update(fixed)
    orc_free = R.solve_lp({c: real_rev[c] for c in in_lp if c in real_rev}, prev_free, caps, delta)
    orc = {c: orc_free.get(c, 0.0) * free for c in in_lp}
    orc.update(fixed)

    def rev(sh):
        return float(sum(sh.get(c, 0.0) * real_rev.get(c, 0.0) for c in R.CROPS))

    return dict(year=Y, unit=unit, region=region, area_ha=area, n_crops_in_lp=len(in_lp),
                rev_actual=rev(act), rev_prev=rev(prev), rev_rec=rev(rec), rev_oracle=rev(orc),
                **{f"rec_{R.CROP_EN[c]}": rec.get(c, 0.0) for c in R.CROPS},
                **{f"act_{R.CROP_EN[c]}": act[c] for c in R.CROPS},
                **{f"prev_{R.CROP_EN[c]}": prev[c] for c in R.CROPS},
                flags=";".join(f"{R.CROP_EN[c]}:{flags[c]}" for c in R.CROPS))


def run_lp(panel, prices, caps, delta, use_cf, cache) -> pd.DataFrame:
    rows = []
    for Y in SEASONS:
        for unit in sorted(panel[panel["year"] == Y]["unit"].unique()):
            region = unit.split("|")[0]
            r = evaluate_unit(panel, prices, unit, region, Y, caps, delta, use_cf, cache)
            if r is not None:
                rows.append(r)
    return pd.DataFrame(rows)


def boot_ci(x: np.ndarray, w: np.ndarray, n: int = 2000):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    vals = (x[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarize(dec: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for Y, g in list(dec.groupby("year")) + [("all", dec)]:
        w = g["area_ha"].to_numpy()
        row = dict(variant=label, season=Y, n_units=len(g))
        for name, col in (("rec_vs_prev", "rev_prev"), ("rec_vs_actual", "rev_actual"), ("oracle_vs_prev", "rev_prev")):
            top = "rev_oracle" if name.startswith("oracle") else "rev_rec"
            rel = (g[top] / g[col] - 1.0).to_numpy()
            row[f"{name}_pct"] = 100 * float(np.sum(rel * w) / w.sum())
            lo, hi = boot_ci(rel, w)
            row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = 100 * lo, 100 * hi
        gain, orc = (g["rev_rec"] - g["rev_prev"]), (g["rev_oracle"] - g["rev_prev"])
        row["oracle_capture"] = float((gain * g["area_ha"]).sum() / (orc * g["area_ha"]).sum()) if (orc * g["area_ha"]).sum() > 0 else np.nan
        row["rec_better_than_prev_share"] = float(np.mean(gain > 1e-9))
        row["rec_worse_than_prev_share"] = float(np.mean(gain < -1e-9))
        row["rec_unchanged_share"] = float(np.mean(np.abs(gain) <= 1e-9))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    panel = R.load_panel(C.DATA_PATH)
    prices = R.load_prices_long(PRICES)
    print(f"панель: {len(panel)} строк, {panel['unit'].nunique()} единиц")

    cf = run_cf(panel)
    cf.to_csv(os.path.join(OUT, "cf_cold_start.csv"), index=False)
    cm = cf_metrics(cf)
    cm.to_csv(os.path.join(OUT, "cf_metrics.csv"), index=False)
    print(f"CF: {len(cf)} пар, {time.time() - t0:.0f} с")
    pd.set_option("display.width", 220)
    print(cm.round(3).to_string())

    cache = {}
    dec_own = run_lp(panel, prices, R.DEFAULT_CAPS, R.DEFAULT_DELTA, use_cf=False, cache=cache)
    dec_cf = run_lp(panel, prices, R.DEFAULT_CAPS, R.DEFAULT_DELTA, use_cf=True, cache=cache)
    dec_own.assign(variant="LP").to_csv(os.path.join(OUT, "lp_decisions.csv"), index=False)
    dec_cf.assign(variant="LP+CF").to_csv(os.path.join(OUT, "lp_decisions_cf.csv"), index=False)
    summ = pd.concat([summarize(dec_own, "LP"), summarize(dec_cf, "LP+CF")])
    summ.to_csv(os.path.join(OUT, "lp_summary.csv"), index=False)
    print(summ.round(2).to_string())

    sens = []
    for delta in (0.05, 0.10, 0.20):
        for sf_cap in (0.0, 0.10, 0.20, 0.30):
            caps = dict(R.DEFAULT_CAPS, **{"Подсолнечник": sf_cap})
            d = run_lp(panel, prices, caps, delta, use_cf=False, cache=cache)
            s = summarize(d, f"delta={delta};sunflower_cap={sf_cap}")
            sens.append(s[s["season"] == "all"].assign(delta=delta, sunflower_cap=sf_cap))
    sens = pd.concat(sens)
    sens.to_csv(os.path.join(OUT, "lp_sensitivity.csv"), index=False)
    print(sens[["delta", "sunflower_cap", "n_units", "rec_vs_prev_pct", "rec_vs_actual_pct", "oracle_vs_prev_pct", "oracle_capture"]].round(2).to_string())

    with open(C.DATA_PATH, "rb") as f1, open(PRICES, "rb") as f2:
        info = dict(data_sha256=hashlib.sha256(f1.read()).hexdigest(), prices_sha256=hashlib.sha256(f2.read()).hexdigest(),
                    seasons=list(SEASONS), cf_years=[CF_YEARS.start, CF_YEARS.stop - 1], alpha=R.ALPHA, k=R.K_NEIGHBORS,
                    hist_window=R.HIST_WINDOW, cf_window=R.CF_WINDOW, caps=R.DEFAULT_CAPS, delta=R.DEFAULT_DELTA,
                    seconds=round(time.time() - t0))
    with open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
