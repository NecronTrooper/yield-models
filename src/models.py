"""
Набор моделей и пространства поиска гиперпараметров.

Все модели оформлены одинаково: Pipeline(preprocess -> model). Предобработка (медианное
заполнение пропусков, стандартизация для линейных моделей и KNN, индикаторы культуры) обучается
только на обучающей части каждого фолда - поэтому утечки из проверочной части нет.

Параметры поиска - примерные диапазоны (см. docs/Описание_датасета_и_моделей.docx, раздел 4).
Отличие от описания в документе: ранняя остановка у XGBoost/CatBoost/HistGB не используется -
число деревьев подбирается поиском вместе с learning_rate (проще и воспроизводимее при вложенной CV).
"""

from dataclasses import dataclass
from typing import Callable

from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


@dataclass
class ModelSpec:
    name: str
    family: str
    build: Callable            # (seed, n_jobs) -> estimator
    space: dict                # распределения для RandomizedSearchCV, ключи без префикса "model__"
    scale: bool = False        # нужна ли стандартизация признаков


def _frac(lo, hi):             # равномерно на [lo, hi]
    return uniform(lo, hi - lo)


def model_zoo() -> dict:
    """Имя -> ModelSpec. XGBoost/LightGBM/CatBoost импортируются лениво (могут быть не установлены)."""
    zoo = {}

    def add(spec):
        zoo[spec.name] = spec

    add(ModelSpec("Ridge", "linear", lambda s, n: Ridge(random_state=s),
                  {"alpha": loguniform(1e-2, 1e4)}, scale=True))
    # Цель в кг/га (стд. ~450), признаки стандартизованы: осмысленная сила штрафа лежит около 1-100,
    # диапазон 1e-4..10 почти не содержал сильной регуляризации и давал проблемы со сходимостью.
    add(ModelSpec("Lasso", "linear", lambda s, n: Lasso(random_state=s, max_iter=20_000),
                  {"alpha": loguniform(1e-2, 1e2)}, scale=True))
    add(ModelSpec("ElasticNet", "linear", lambda s, n: ElasticNet(random_state=s, max_iter=20_000),
                  {"alpha": loguniform(1e-2, 1e2), "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9, 0.95]}, scale=True))
    add(ModelSpec("KNN", "instance", lambda s, n: KNeighborsRegressor(),
                  {"n_neighbors": randint(3, 51), "weights": ["uniform", "distance"], "p": [1, 2]}, scale=True))
    add(ModelSpec("ExtraTrees", "bagging", lambda s, n: ExtraTreesRegressor(random_state=s, n_jobs=n),
                  {"n_estimators": [300, 500, 800], "max_features": _frac(0.3, 1.0),
                   "min_samples_leaf": randint(1, 11), "max_depth": [None, 10, 20]}))
    add(ModelSpec("AdaBoost", "boosting",
                  lambda s, n: AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4), random_state=s),
                  {"n_estimators": randint(50, 401), "learning_rate": loguniform(0.01, 1.0),
                   "loss": ["linear", "square", "exponential"], "estimator__max_depth": randint(3, 7)}))
    add(ModelSpec("GradientBoosting", "boosting", lambda s, n: GradientBoostingRegressor(random_state=s),
                  {"n_estimators": randint(100, 701), "learning_rate": loguniform(0.01, 0.2),
                   "max_depth": randint(2, 6), "subsample": _frac(0.5, 1.0),
                   "min_samples_leaf": randint(1, 21), "loss": ["squared_error", "huber"]}))
    add(ModelSpec("HistGradientBoosting", "boosting",
                  lambda s, n: HistGradientBoostingRegressor(random_state=s, early_stopping=False),
                  {"learning_rate": loguniform(0.02, 0.2), "max_iter": randint(200, 801),
                   "max_leaf_nodes": randint(8, 64), "min_samples_leaf": randint(10, 51),
                   "l2_regularization": loguniform(1e-3, 10)}))

    def xgb(s, n):
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=s, n_jobs=n, tree_method="hist", verbosity=0)
    add(ModelSpec("XGBoost", "boosting", xgb,
                  {"n_estimators": randint(200, 801), "learning_rate": loguniform(0.01, 0.2),
                   "max_depth": randint(3, 9), "min_child_weight": randint(1, 11),
                   "subsample": _frac(0.5, 1.0), "colsample_bytree": _frac(0.5, 1.0),
                   "reg_lambda": loguniform(0.1, 10), "reg_alpha": loguniform(1e-3, 5)}))

    def lgbm(s, n):
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=s, n_jobs=n, verbosity=-1, subsample_freq=1)
    add(ModelSpec("LightGBM", "boosting", lgbm,
                  {"n_estimators": randint(200, 801), "learning_rate": loguniform(0.01, 0.2),
                   "num_leaves": randint(7, 64), "min_child_samples": randint(10, 51),
                   "subsample": _frac(0.5, 1.0), "colsample_bytree": _frac(0.5, 1.0),
                   "reg_lambda": loguniform(1e-3, 10), "reg_alpha": loguniform(1e-3, 5)}))

    def cat(s, n):
        from catboost import CatBoostRegressor
        # Параметры поиска заданы явно (значения по умолчанию CatBoost): иначе get_params() их не
        # показывает, и sklearn-поиск/клонирование теряет настройки.
        return CatBoostRegressor(random_seed=s, thread_count=n, verbose=0, allow_writing_files=False,
                                 iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=3.0)
    add(ModelSpec("CatBoost", "boosting", cat,
                  {"iterations": randint(300, 1001), "learning_rate": loguniform(0.02, 0.2),
                   "depth": randint(4, 9), "l2_leaf_reg": _frac(1.0, 10.0)}))

    # Методы, часто встречающиеся в литературе по прогнозу урожайности (SVR, многослойный перцептрон).
    # Цель стандартизуется внутри модели (кг/га имеет масштаб сотен), поэтому C, epsilon и alpha безразмерны;
    # ключи поиска получают префикс regressor__ (параметры обёрнутой модели).
    add(ModelSpec("SVR", "kernel",
                  lambda s, n: TransformedTargetRegressor(regressor=SVR(kernel="rbf", cache_size=500),
                                                          transformer=StandardScaler()),
                  {"regressor__C": loguniform(0.1, 100), "regressor__epsilon": _frac(0.01, 0.3),
                   "regressor__gamma": loguniform(1e-4, 1e-1)}, scale=True))
    add(ModelSpec("MLP", "neural",
                  lambda s, n: TransformedTargetRegressor(
                      regressor=MLPRegressor(max_iter=600, early_stopping=True, n_iter_no_change=20,
                                             validation_fraction=0.15, random_state=s),
                      transformer=StandardScaler()),
                  {"regressor__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32)],
                   "regressor__alpha": loguniform(1e-3, 1.0),
                   "regressor__learning_rate_init": loguniform(1e-4, 1e-2)}, scale=True))
    return zoo


# Порядок строк как в Таблице 1 задания; XGBoost и LightGBM - одна строка таблицы
TABLE1_ROWS = [
    ("Ridge", ["Ridge"]),
    ("Lasso", ["Lasso"]),
    ("Elastic Net", ["ElasticNet"]),
    ("KNN Regression", ["KNN"]),
    ("Extra Trees Regression", ["ExtraTrees"]),
    ("Adaptive Boosting (Classic Boosting)", ["AdaBoost"]),
    ("Gradient Boosting Regression", ["GradientBoosting"]),
    ("High-Performance Boosting (XGBoost & LightGBM)", ["XGBoost", "LightGBM"]),
    ("CatBoost", ["CatBoost"]),
    ("HistGradientBoosting", ["HistGradientBoosting"]),
]


def build_pipeline(spec: ModelSpec, numeric: list, categorical: list, seed: int, n_jobs: int) -> Pipeline:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if spec.scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), numeric)]
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("model", spec.build(seed, n_jobs))])


def prefixed_space(spec: ModelSpec) -> dict:
    return {f"model__{k}": v for k, v in spec.space.items()}
