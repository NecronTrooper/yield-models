import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

import config as C
from data import block_of, resolve_features
from forward import baseline_preds, forward_splits
from importance import permuted_rmse


def test_resolve_named_sets_and_blocks():
    assert len(resolve_features("A")) == 46
    assert len(resolve_features("B")) == 27
    assert len(resolve_features("climate+soil")) == len(C.CLIMATE) + len(C.SOIL)
    assert resolve_features("soil+coords") == C.SOIL + C.COORDS


def test_resolve_rejects_unknown_block():
    with pytest.raises(ValueError):
        resolve_features("climate+weather")


def test_resolve_has_no_duplicates_and_no_forbidden():
    cols = resolve_features("climate+soil+lags+coords")
    assert len(cols) == len(set(cols))
    assert not set(cols) & set(C.FORBIDDEN_FEATURES)


def test_block_of():
    assert block_of("gs_precip_mm") == "climate"
    assert block_of("soil_phh2o_0_30") == "soil"
    assert block_of("yield_kgha_lag1") == "lags"
    assert block_of("lat") == "coords"
    assert block_of("crop") == "crop"


def test_forward_splits_never_use_future_years():
    years = pd.Series(np.repeat(np.arange(1995, 2026), 4))
    splits = forward_splits(years, 2005)
    assert [s[2] for s in splits] == list(range(2005, 2026))
    for tr, te, t in splits:
        assert years.iloc[tr].max() < t
        assert (years.iloc[te] == t).all()
        assert not set(tr) & set(te)


def test_forward_baselines_use_only_training_rows(tiny_sample):
    years = tiny_sample.groups
    tr, te, _ = forward_splits(years, 2015)[0]
    preds = baseline_preds(tiny_sample, tr, te)
    assert preds["Baseline: среднее"][0] == pytest.approx(tiny_sample.y.iloc[tr].mean())


def _fit_linear():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400), "c": rng.normal(size=400)})
    y = 3 * X["a"].values + rng.normal(0, 0.1, 400)        # зависит только от a
    pipe = Pipeline([("m", LinearRegression())]).fit(X, y)
    return pipe, X, y


def test_permuting_relevant_feature_hurts_irrelevant_does_not():
    pipe, X, y = _fit_linear()
    rng = np.random.default_rng(1)
    base = float(np.sqrt(np.mean((y - pipe.predict(X)) ** 2)))
    assert permuted_rmse(pipe, X, y, ["a"], rng, 5) > 10 * base
    assert permuted_rmse(pipe, X, y, ["b"], rng, 5) == pytest.approx(base, rel=0.05)


def test_block_permutation_uses_one_row_permutation_for_all_columns():
    pipe, X, y = _fit_linear()
    seen = {}

    class Spy:
        def predict(self, Xp):
            seen["X"] = Xp.copy()
            return np.zeros(len(Xp))

    permuted_rmse(Spy(), X, y, ["a", "b"], np.random.default_rng(2), 1)
    Xp = seen["X"]
    # пары (a, b) остались теми же строками, но переставлены целиком; столбец c не тронут
    assert set(map(tuple, Xp[["a", "b"]].round(9).values)) == set(map(tuple, X[["a", "b"]].round(9).values))
    assert (Xp["c"].values == X["c"].values).all()
    assert not (Xp["a"].values == X["a"].values).all()
