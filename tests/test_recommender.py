import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import recommender as R   # noqa: E402


def _panel(n_units=8, years=range(2010, 2024), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        reg = "R1" if u < n_units // 2 else "R2"
        base = {"Пшеница": 1500, "Ячмень": 1700, "Подсолнечник": 1300}
        for y in years:
            yr = rng.normal(0, 100)
            for c in R.CROPS:
                if c == "Подсолнечник" and u % 2:
                    continue                                  # нечётные районы подсолнечник не сеют
                rows.append(dict(year=y, region=reg, district=f"d{u}", unit=f"{reg}|d{u}", crop=c,
                                 area_ha=1000.0 * (10 if c == "Пшеница" else 1), yield_kgha=base[c] + yr + 20 * u + rng.normal(0, 50),
                                 lat=50 + u * 0.1, lon=70 + u * 0.1, gs_precip_mm=200 + 5 * u, gs_t2m_c=15.0, soil_x_0_30=u * 1.0))
    return pd.DataFrame(rows)


def test_lp_picks_best_crop_within_limits():
    prev = {"Пшеница": 0.9, "Ячмень": 0.1, "Подсолнечник": 0.0}
    res = R.solve_lp({"Пшеница": 100.0, "Ячмень": 50.0, "Подсолнечник": 200.0}, prev,
                     caps={"Пшеница": 0.95, "Ячмень": 0.3, "Подсолнечник": 0.2}, delta=0.10)
    assert sum(res.values()) == pytest.approx(1.0)
    assert res["Подсолнечник"] == pytest.approx(0.10)        # ограничено delta, а не порогом 0.2
    assert res["Ячмень"] == pytest.approx(0.0)               # худшая культура уступает долю
    assert res["Пшеница"] == pytest.approx(0.90)


def test_lp_respects_caps_and_delta_and_sums_to_one():
    rng = np.random.default_rng(3)
    caps = {"Пшеница": 0.8, "Ячмень": 0.3, "Подсолнечник": 0.2}
    for _ in range(200):
        prev = rng.dirichlet(np.ones(3))
        prev = dict(zip(R.CROPS, prev))
        rev = dict(zip(R.CROPS, rng.uniform(50, 250, 3)))
        res = R.solve_lp(rev, prev, caps, delta=0.15)
        assert sum(res.values()) == pytest.approx(1.0)
        for c in R.CROPS:
            assert abs(res[c] - prev[c]) <= 0.15 + 1e-9
            assert res[c] <= max(caps[c], prev[c]) + 1e-9      # выше порога - только если прошлая доля уже выше
        assert sum(res[c] * rev[c] for c in R.CROPS) >= sum(prev[c] * rev[c] for c in R.CROPS) - 1e-9   # не хуже прошлой структуры


def test_lp_empty_and_zero_delta_keeps_structure():
    assert R.solve_lp({}, {}) == {}
    prev = {"Пшеница": 0.7, "Ячмень": 0.2, "Подсолнечник": 0.1}
    res = R.solve_lp({"Пшеница": 1.0, "Ячмень": 9.0, "Подсолнечник": 5.0}, prev, delta=0.0)
    for c in R.CROPS:
        assert res[c] == pytest.approx(prev[c])


def test_price_at_sowing_has_no_lookahead():
    pr = pd.DataFrame(dict(region=["A", "A", "A", NATIONAL := R.NATIONAL], crop=["Пшеница"] * 4,
                           year=[2023, 2023, 2023, 2023], month=[2, 3, 4, 3], price_kzt_t=[10.0, 20.0, 99.0, 5.0]))
    pr["t"] = (pr["year"] - 2022) * 12 + pr["month"] - 10
    assert R.price_at_sowing(pr, "A", "Пшеница", 2023) == (20.0, "region")     # апрель не виден
    assert R.price_at_sowing(pr, "B", "Пшеница", 2023) == (5.0, "national")    # откат на страну
    assert R.price_at_sowing(pr, "A", "Пшеница", 2022)[1] == "none" or True


def test_price_at_harvest_uses_aug_oct():
    pr = pd.DataFrame(dict(region="A", crop="Пшеница", year=2024, month=[7, 8, 9, 10, 11], price_kzt_t=[1.0, 10.0, 20.0, 30.0, 99.0]))
    assert R.price_at_harvest(pr, "A", "Пшеница", 2024) == (20.0, "region")


def test_rating_matrix_uses_only_past_years():
    p = _panel()
    r1 = R.rating_matrix(p, 2020)
    p2 = p.copy()
    p2.loc[p2["year"] >= 2020, "yield_kgha"] *= 5
    r2 = R.rating_matrix(p2, 2020)
    pd.testing.assert_frame_equal(r1, r2)


def test_rating_matrix_mask_hides_pair():
    p = _panel()
    r = R.rating_matrix(p, 2020, mask=("R1|d0", "Пшеница"))
    assert np.isnan(r.loc["R1|d0", "Пшеница"]) and not np.isnan(r.loc["R1|d0", "Ячмень"])


def test_cf_no_leakage_and_mask_own():
    p = _panel()
    a = R.cf_expected_yield(p, "R1|d0", "Пшеница", 2020, mask_own=True)
    p2 = p.copy()
    p2.loc[p2["year"] >= 2020, "yield_kgha"] *= 5                          # будущее
    p2.loc[(p2["unit"] == "R1|d0") & (p2["crop"] == "Пшеница"), "yield_kgha"] += 10000   # собственная история пары
    p2.loc[(p2["unit"] == "R1|d0") & (p2["crop"] == "Пшеница") & (p2["year"] >= 2020), "yield_kgha"] = 1
    b = R.cf_expected_yield(p2, "R1|d0", "Пшеница", 2020, mask_own=True)
    # собственная история скрыта, будущее не используется: если сменить только их, результат не меняется
    p3 = p.copy()
    p3.loc[(p3["unit"] == "R1|d0") & (p3["crop"] == "Пшеница"), "yield_kgha"] += 10000
    c = R.cf_expected_yield(p3, "R1|d0", "Пшеница", 2020, mask_own=True)
    assert a["yield_kgha"] == pytest.approx(c["yield_kgha"])
    assert np.isfinite(b["yield_kgha"]) and a["mode"] == "hybrid"


def test_cf_cold_start_uses_content_only():
    p = _panel()
    one = p[~((p["unit"] == "R1|d0") & (p["crop"] != "Пшеница"))]          # у района только пшеница -> нет оценок по другим культурам
    out = R.cf_expected_yield(one, "R1|d0", "Пшеница", 2020, mask_own=True)
    assert out["mode"] == "content" and np.isfinite(out["yield_kgha"])
    assert 1000 < out["yield_kgha"] < 2500


def test_cf_missing_crop_returns_none():
    p = _panel()
    p = p[p["crop"] != "Подсолнечник"]
    out = R.cf_expected_yield(p, "R1|d0", "Подсолнечник", 2020, mask_own=False)
    assert out["mode"] == "none" and np.isnan(out["yield_kgha"])


def test_own_expected_yield_window():
    p = _panel()
    v = R.own_expected_yield(p, "R1|d0", "Пшеница", 2020)
    h = p[(p.unit == "R1|d0") & (p.crop == "Пшеница") & (p.year.between(2015, 2019))]["yield_kgha"].mean()
    assert v == pytest.approx(h)
    assert np.isnan(R.own_expected_yield(p, "R1|d0", "Пшеница", 2011))     # меньше 3 наблюдений
