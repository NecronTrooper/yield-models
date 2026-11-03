import numpy as np
import pytest

from models import TABLE1_ROWS, build_pipeline, model_zoo, prefixed_space

ZOO = model_zoo()
EXTRA = {"SVR", "MLP"}     # добавлены сверх задания по результатам обзора литературы
OPTIONAL = {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost"}


def test_zoo_covers_assignment_algorithms():
    assert len(ZOO) == 13     # 11 моделей Table 1 (строка XGBoost+LightGBM содержит две) + SVR и MLP из литературы
    in_table = {m for _, ms in TABLE1_ROWS for m in ms}
    assert in_table == set(ZOO) - EXTRA
    assert len(in_table) == 11
    assert len(TABLE1_ROWS) == 10


@pytest.mark.parametrize("name", list(ZOO))
def test_search_space_keys_are_real_parameters(name, tiny_sample):
    """Опечатка в имени гиперпараметра иначе проявилась бы только в середине долгого запуска."""
    pytest.importorskip(OPTIONAL.get(name, "sklearn"))
    pipe = build_pipeline(ZOO[name], tiny_sample.numeric, [], 0, 1)
    params = pipe.get_params()
    missing = [k for k in prefixed_space(ZOO[name]) if k not in params]
    assert not missing, missing


@pytest.mark.parametrize("name", list(ZOO))
def test_each_model_fits_and_predicts_with_missing_values(name, tiny_sample):
    pytest.importorskip(OPTIONAL.get(name, "sklearn"))
    pipe = build_pipeline(ZOO[name], tiny_sample.numeric, [], 0, 1)
    # у выборки есть NaN в yield_kgha_lag1 - конвейер обязан их заполнить
    pipe.fit(tiny_sample.X, tiny_sample.y)
    pred = pipe.predict(tiny_sample.X)
    assert pred.shape == (len(tiny_sample.X),) and np.isfinite(pred).all()


def test_linear_knn_svr_mlp_are_scaled_trees_are_not():
    scaled = {n for n, s in ZOO.items() if s.scale}
    assert scaled == {"Ridge", "Lasso", "ElasticNet", "KNN", "SVR", "MLP"}
