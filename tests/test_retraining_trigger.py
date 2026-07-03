from src.monitoring.retraining_trigger import (
    build_blocked_by,
    build_retraining_decision,
    build_triggered_by,
)


def test_retraining_not_required_when_budget_is_critical_but_drift_is_healthy(
    sample_monitoring_summary_no_retraining,
):
    decision = build_retraining_decision(sample_monitoring_summary_no_retraining)

    assert decision["retraining_required"] is False
    assert decision["overall_status"] == "critical"
    assert decision["triggered_by"] == []
    assert "data_drift is healthy" in decision["blocked_by"]
    assert "forecast_performance is not critical" in decision["blocked_by"]
    assert "anomaly_detection is not critical" in decision["blocked_by"]
    assert (
        decision["recommended_next_step"]
        == "Investigate budget risk and cost anomalies before retraining."
    )


def test_triggered_by_when_drift_and_performance_are_critical(
    sample_monitoring_summary_with_retraining,
):
    triggered_by = build_triggered_by(sample_monitoring_summary_with_retraining)

    assert "critical data drift" in triggered_by
    assert "critical forecast performance" in triggered_by


def test_blocked_by_when_retraining_is_not_recommended(
    sample_monitoring_summary_no_retraining,
):
    blocked_by = build_blocked_by(sample_monitoring_summary_no_retraining)

    assert "data_drift is healthy" in blocked_by
    assert "forecast_performance is not critical" in blocked_by
    assert "anomaly_detection is not critical" in blocked_by