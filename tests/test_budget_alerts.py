from src.monitoring.budget_alerts import (
    calculate_budget_risk_summary,
    determine_budget_alert_status,
    generate_budget_alerts,
)


def test_calculate_budget_risk_summary(sample_budget_forecast_data):
    summary = calculate_budget_risk_summary(sample_budget_forecast_data)

    assert summary["total_rows"] == 4
    assert summary["count_low"] == 1
    assert summary["count_medium"] == 1
    assert summary["count_high"] == 2
    assert summary["high_rate"] == 0.5
    assert summary["total_cost"] == 640.0
    assert summary["mean_cost"] == 160.0


def test_determine_budget_alert_status_healthy():
    status = determine_budget_alert_status(high_count=0)

    assert status == "healthy"


def test_determine_budget_alert_status_warning():
    status = determine_budget_alert_status(high_count=3)

    assert status == "warning"


def test_determine_budget_alert_status_critical():
    status = determine_budget_alert_status(high_count=5)

    assert status == "critical"


def test_generate_budget_alerts_returns_expected_structure(sample_budget_forecast_data):
    summary = calculate_budget_risk_summary(sample_budget_forecast_data)

    alerts = generate_budget_alerts(
        df=sample_budget_forecast_data,
        summary=summary,
    )

    assert alerts["alert_status"] == "healthy"
    assert alerts["summary"]["count_high"] == 2
    assert "top_services_by_predicted_cost" in alerts
    assert "top_teams_by_predicted_cost" in alerts
    assert "top_projects_by_predicted_cost" in alerts
    assert "recommended_actions" in alerts