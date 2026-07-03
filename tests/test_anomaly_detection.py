from src.monitoring.detect_anomalies import (
    calculate_error_features,
    classify_anomaly_severity,
    detect_cost_anomalies,
    generate_anomaly_report,
)


def test_calculate_error_features(sample_anomaly_merged_data):
    df = calculate_error_features(sample_anomaly_merged_data)

    assert "absolute_error" in df.columns
    assert "percentage_error" in df.columns
    assert "cost_ratio" in df.columns
    assert "cost_over_prediction" in df.columns

    assert df.loc[0, "absolute_error"] == 5.0
    assert df.loc[1, "cost_over_prediction"] == 100.0


def test_classify_anomaly_severity_normal():
    severity = classify_anomaly_severity(1.10)

    assert severity == "normal"


def test_classify_anomaly_severity_warning():
    severity = classify_anomaly_severity(1.40)

    assert severity == "warning"


def test_classify_anomaly_severity_critical():
    severity = classify_anomaly_severity(1.80)

    assert severity == "critical"


def test_detect_cost_anomalies(sample_anomaly_merged_data):
    df = calculate_error_features(sample_anomaly_merged_data)
    df = detect_cost_anomalies(df)

    assert "anomaly_detected" in df.columns
    assert "anomaly_severity" in df.columns
    assert bool(df.loc[0, "anomaly_detected"]) is False
    assert bool(df.loc[1, "anomaly_detected"]) is True
    assert bool(df.loc[2, "anomaly_detected"]) is True


def test_generate_anomaly_report(sample_anomaly_merged_data):
    df = calculate_error_features(sample_anomaly_merged_data)
    df = detect_cost_anomalies(df)

    report = generate_anomaly_report(df)

    assert report["total_rows"] == 3
    assert report["anomalies_detected"] == 2
    assert report["critical_anomalies"] == 1
    assert report["warning_anomalies"] == 1
    assert report["normal_rows"] == 1