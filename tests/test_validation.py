import numpy as np

import config as C
from models import model_zoo
from validation import outer_splits, run_baselines, run_model


def test_by_year_folds_never_share_years(wheat_a):
    for tr, te in outer_splits("by_year", len(wheat_a.X), wheat_a.groups):
        assert not set(wheat_a.groups.iloc[tr]) & set(wheat_a.groups.iloc[te])


def test_random_folds_partition_all_rows(wheat_a):
    splits = outer_splits("random", len(wheat_a.X), wheat_a.groups)
    assert len(splits) == C.N_OUTER_FOLDS
    test_idx = np.concatenate([te for _, te in splits])
    assert sorted(test_idx) == list(range(len(wheat_a.X)))
    for tr, te in splits:
        assert not set(tr) & set(te)


def test_splits_are_reproducible(wheat_a):
    a = outer_splits("random", len(wheat_a.X), wheat_a.groups)
    b = outer_splits("random", len(wheat_a.X), wheat_a.groups)
    assert all((x[1] == y[1]).all() for x, y in zip(a, b))


def test_run_model_end_to_end_on_synthetic(tiny_sample):
    fold_df, oof_df = run_model(model_zoo()["Ridge"], tiny_sample, "by_year", n_iter=2, n_folds=3)
    assert len(fold_df) == 3 and np.isfinite(fold_df["rmse"]).all()
    assert len(oof_df) == len(tiny_sample.X)          # каждая строка предсказана ровно один раз
    # зависимость в синтетике линейная - Ridge должна быть сильно лучше среднего
    base, _ = run_baselines(tiny_sample, "by_year", n_folds=3)
    mean_rmse = base[base.model == "Baseline: среднее"]["rmse"].mean()
    assert fold_df["rmse"].mean() < 0.5 * mean_rmse


def test_by_year_oof_years_do_not_overlap_between_folds(tiny_sample):
    _, oof = run_model(model_zoo()["Ridge"], tiny_sample, "by_year", n_iter=2, n_folds=3)
    folds = list(oof.groupby("fold")["year"].apply(set))
    assert not (folds[0] & folds[1]) and not (folds[0] & folds[2]) and not (folds[1] & folds[2])


def test_baselines_use_train_statistics_only(tiny_sample):
    _, oof = run_baselines(tiny_sample, "random", n_folds=3)
    # прогноз «среднее» одинаков внутри фолда и равен среднему обучающей части: по фолдам он разный
    p = oof[oof.model == "Baseline: среднее"].groupby("fold")["y_pred"].first()
    assert p.nunique() == 3
