from src.features.build_features import (
    build_features,
    create_budget_features,
    create_growth_features,
    create_lag_features,
    create_rolling_features,
)


def test_create_lag_features(sample_cost_data):
    df = create_lag_features(sample_cost_data)

    assert "lag_1_cost" in df.columns
    assert "lag_7_cost" in df.columns
    assert "lag_14_cost" in df.columns


def test_create_rolling_features(sample_cost_data):
    df = create_lag_features(sample_cost_data)
    df = create_rolling_features(df)

    assert "rolling_mean_7" in df.columns
    assert "rolling_mean_14" in df.columns
    assert "rolling_std_7" in df.columns


def test_create_growth_features(sample_cost_data):
    df = create_lag_features(sample_cost_data)
    df = create_growth_features(df)

    assert "cost_growth_1d" in df.columns
    assert "cost_growth_7d" in df.columns


def test_create_budget_features(sample_cost_data):
    df = create_budget_features(sample_cost_data)

    assert "budget_available_ratio" in df.columns


def test_build_features_creates_expected_columns(sample_cost_data):
    df = build_features(sample_cost_data)

    expected_columns = [
        "lag_1_cost",
        "lag_7_cost",
        "lag_14_cost",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_std_7",
        "cost_growth_1d",
        "cost_growth_7d",
        "budget_available_ratio",
    ]

    for column in expected_columns:
        assert column in df.columns