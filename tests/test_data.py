import config as C
from data import build_sample, select_rows


def test_wheat_sample_size_and_features(wheat_a):
    """Числа совпадают с описанием датасета (docs): 1607 строк пшеницы, 46 признаков набора A."""
    assert len(wheat_a.X) == 1607
    assert len(wheat_a.numeric) == 46
    assert wheat_a.categorical == []


def test_three_crops_sample(dataset):
    s = build_sample(dataset, "three", "A")
    assert len(s.X) == 3807
    assert s.categorical == ["crop"]
    assert set(s.meta["crop"]) == set(C.CROP_SCOPES["three"])


def test_feature_set_b_is_known_at_sowing(dataset):
    b = build_sample(dataset, "wheat", "B")
    assert len(b.numeric) == 27
    # погода вегетации в наборе B запрещена
    growing_season = {"gs_precip_mm", "gs_t2m_c", "mayjul_precip_mm", "junaug_t2m_c", "jul_soil_water_l1"}
    assert not growing_season & set(b.numeric)


def test_no_leakage_columns_in_any_feature_set():
    for name, cols in C.FEATURE_SETS.items():
        assert not set(cols) & set(C.FORBIDDEN_FEATURES), name


def test_feature_columns_exist_in_snapshot(dataset):
    for name, cols in C.FEATURE_SETS.items():
        missing = [c for c in cols if c not in dataset.columns]
        assert not missing, (name, missing)


def test_selected_rows_satisfy_filters(dataset):
    rows = select_rows(dataset, C.CROP_SCOPES["three"])
    assert (rows["is_group"] == 0).all()
    assert (rows["yield_derived"] == 0).all()
    assert (rows["area_suspect"] == 0).all()
    assert rows[C.TARGET].notna().all() and (rows[C.TARGET] > 0).all()


def test_target_not_in_features(wheat_a):
    assert C.TARGET not in wheat_a.X.columns
