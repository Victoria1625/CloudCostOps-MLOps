from src.monitoring.detect_drift import (
    calculate_categorical_drift,
    calculate_numeric_drift,
)


def test_calculate_numeric_drift_detects_mean_shift(
    sample_drift_train_data,
    sample_drift_production_data,
):
    result = calculate_numeric_drift(
        train_series=sample_drift_train_data["lag_1_cost"],
        production_series=sample_drift_production_data["lag_1_cost"],
        column="lag_1_cost",
    )

    assert result["feature"] == "lag_1_cost"
    assert result["type"] == "numeric"
    assert result["drift_detected"] is True
    assert result["relative_difference"] > result["threshold"]


def test_calculate_categorical_drift_detects_distribution_shift(
    sample_drift_train_data,
    sample_drift_production_data,
):
    result = calculate_categorical_drift(
        train_series=sample_drift_train_data["service"],
        production_series=sample_drift_production_data["service"],
        column="service",
    )

    assert result["feature"] == "service"
    assert result["type"] == "categorical"
    assert result["drift_detected"] is True
    assert result["max_distribution_difference"] > result["threshold"]