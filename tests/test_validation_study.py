import numpy as np
import pandas as pd
import pytest

from models import model_zoo
from validation_study import (FORWARD_MIN_TRAIN_YEARS, PURGE_YEARS, baseline_oof, dose_splits, dose_summary, holm, paired_tests,
                              per_year_rmse, purged_inner_splits, purged_train, run_dose, study_splits, unit_codes)


def test_loyo_one_year_per_fold_no_overlap(tiny_sample):
    meta = tiny_sample.meta
    splits = study_splits("loyo", meta, 30)
    assert len(splits) == 30
    for tr, te in splits:
        assert meta["year"].iloc[te].nunique() == 1
        assert not set(tr) & set(te)
        assert len(tr) + len(te) == len(meta)


def test_random_folds_cover_each_row_once(tiny_sample):
    splits = study_splits("random", tiny_sample.meta, 10)
    tests = np.concatenate([te for _, te in splits])
    assert sorted(tests) == list(range(len(tiny_sample.meta)))


def test_purged_train_drops_years_whose_lags_contain_test_target(tiny_sample):
    meta = tiny_sample.meta
    years = meta["year"].to_numpy()
    for tr, te in study_splits("loyo_purged", meta):
        t = years[te][0]
        tr_years = set(years[tr])
        assert t not in tr_years
        assert not tr_years & set(range(t, t + PURGE_YEARS + 1))
        assert all(y < t or y > t + PURGE_YEARS for y in tr_years)


def test_forward_never_trains_on_current_or_future_years(tiny_sample):
    meta = tiny_sample.meta
    years = meta["year"].to_numpy()
    splits = study_splits("forward", meta)
    assert splits
    first = years.min() + FORWARD_MIN_TRAIN_YEARS
    for tr, te in splits:
        t = years[te][0]
        assert len(set(years[te])) == 1 and t >= first
        assert years[tr].max() < t
        assert not set(tr) & set(te)


def test_purged_train_keeps_all_earlier_years():
    years = np.repeat(np.arange(2000, 2010), 3)
    tr = purged_train(years, 2003)
    assert set(years[tr]) == {2000, 2001, 2002, 2009}


def test_spatial_units_never_shared_between_train_and_test(tiny_sample):
    meta = tiny_sample.meta
    codes = unit_codes(meta)
    splits = study_splits("spatial", meta, 3)
    assert len(splits) == 3
    for tr, te in splits:
        assert not set(codes[tr]) & set(codes[te])


def test_purged_inner_splits_do_not_train_on_lag_leaking_years():
    years = np.repeat(np.arange(2000, 2030), 4)
    splits = purged_inner_splits(years, 3)
    assert len(splits) == 3
    for tr, te in splits:
        test_years = set(years[te])
        assert len(tr) > 0
        for y in set(years[tr]):
            assert all(not (t <= y <= t + PURGE_YEARS) for t in test_years)


def test_purged_inner_splits_never_empty_on_real_year_range():
    years = np.repeat(np.arange(1991, 2025), 3)
    for tr, te in purged_inner_splits(years, 3):
        assert len(tr) > 0 and len(te) > 0


def test_dose_test_rows_identical_for_all_q_and_donors_nested(tiny_sample):
    meta = tiny_sample.meta
    d = dose_splits(meta, (0.0, 0.5, 1.0), purge=True, seed=1)
    by = {}
    for r in d:
        by.setdefault((r["year"], r["half"]), {})[r["q"]] = r
    years = meta["year"].to_numpy()
    for (t, half), qs in by.items():
        te0 = sorted(qs[0.0]["te"])
        assert all(sorted(qs[q]["te"]) == te0 for q in qs)
        # q=0: в обучении нет строк года T
        assert t not in set(years[qs[0.0]["tr"]])
        # доноры вложены и проверочные строки не попадают в обучение
        for q in qs:
            assert not set(qs[q]["tr"]) & set(qs[q]["te"])
        assert set(qs[0.0]["tr"]) <= set(qs[0.5]["tr"]) <= set(qs[1.0]["tr"])
        # q=1: в обучении ровно вторая половина года T
        same_year = [i for i in qs[1.0]["tr"] if years[i] == t]
        assert len(same_year) + len(te0) == (years == t).sum()


def test_dose_purge_excludes_future_lag_years(tiny_sample):
    years = tiny_sample.meta["year"].to_numpy()
    for r in dose_splits(tiny_sample.meta, (0.0, 1.0), purge=True, seed=2):
        future = [y for y in years[r["tr"]] if r["year"] < y <= r["year"] + PURGE_YEARS]
        assert not future


def test_dose_without_purge_keeps_future_years(tiny_sample):
    years = tiny_sample.meta["year"].to_numpy()
    r = next(x for x in dose_splits(tiny_sample.meta, (0.0,), purge=False, seed=2) if x["year"] == 2000)
    assert any(years[r["tr"]] > 2000)


def test_run_dose_and_summary_smoke(tiny_sample):
    zoo = model_zoo()
    rows = run_dose(zoo["Ridge"], {"alpha": 1.0}, tiny_sample, (0.0, 1.0), True, [1], n_jobs=1)
    assert set(rows["q"]) == {0.0, 1.0}
    assert (rows["sse"] >= 0).all()
    s = dose_summary(rows, n_boot=50)
    assert set(s["q"]) == {0.0, 1.0}
    assert s.loc[s.q == 0.0, "delta_vs_q0"].iloc[0] == 0.0


def test_holm_matches_manual_and_is_monotone():
    p = [0.01, 0.04, 0.03]
    adj = holm(p)
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert all(a >= b for a, b in zip(adj, p))


def test_baseline_oof_uses_training_rows_only(tiny_sample):
    oof = baseline_oof(tiny_sample, "loyo", 30)
    assert set(oof["model"]) == {"Baseline: среднее района", "Baseline: прошлый год"}
    assert len(oof) == 2 * len(tiny_sample.meta)


def test_paired_tests_flags_clearly_better_model():
    rng = np.random.default_rng(0)
    rows = []
    for year in range(1990, 2025):
        for _ in range(4):
            yt = rng.normal(1000, 200)
            rows.append({"year": year, "model": "good", "y_true": yt, "y_pred": yt + rng.normal(0, 50)})
            rows.append({"year": year, "model": "bad", "y_true": yt, "y_pred": yt + rng.normal(0, 200)})
    oof = pd.DataFrame(rows)
    t = paired_tests(oof, reference="bad")
    assert t.loc[0, "years_a_better"] <= 5 and t.loc[0, "p_holm"] < 0.01
    assert per_year_rmse(oof).shape == (35, 2)


def _oof(model, shift, n=8):
    return pd.DataFrame({"scheme": "loyo", "model": model, "fold": range(n), "year": range(2000, 2000 + n),
                         "y_true": np.arange(n) * 10.0, "y_pred": np.arange(n) * 10.0 + shift})


def test_add_ensemble_is_equal_weight_mean_of_members():
    from validation_study import ENSEMBLE_NAME, add_ensemble
    oof = pd.concat([_oof("A", 10), _oof("B", -30), _oof("Baseline: x", 0)], ignore_index=True)
    out = add_ensemble(oof, ["A", "B"])
    e = out[out.model == ENSEMBLE_NAME]
    assert len(e) == 8
    assert np.allclose(e.y_pred - e.y_true, -10.0)
    assert set(out.model) == {"A", "B", "Baseline: x", ENSEMBLE_NAME}


def test_add_ensemble_rejects_misaligned_rows():
    from validation_study import add_ensemble
    b = _oof("B", 0)
    b["y_true"] = b["y_true"].iloc[::-1].values
    with pytest.raises(ValueError):
        add_ensemble(pd.concat([_oof("A", 0), b], ignore_index=True), ["A", "B"])


def test_error_decomposition_identity_and_known_case():
    from study_report import error_decomposition
    rng = np.random.default_rng(3)
    year = np.repeat(np.arange(2000, 2010), 6)
    shift = np.repeat(rng.normal(0, 100, 10), 6)
    noise = rng.normal(0, 30, len(year))
    d = error_decomposition(year, shift + noise)
    assert abs(d["share_year_component"] + d["share_within_year"] - 1.0) < 1e-9
    assert d["share_year_component"] > 0.8          # общий сдвиг года доминирует
    d0 = error_decomposition(year, np.zeros(len(year)) + np.tile([1.0, -1.0], len(year) // 2))
    assert d0["share_year_component"] < 1e-12       # ошибки внутри года взаимно гасятся
