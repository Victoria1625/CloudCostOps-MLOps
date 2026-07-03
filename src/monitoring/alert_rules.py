from src.config import (
    ANOMALY_RATE_CRITICAL_THRESHOLD,
    ANOMALY_RATE_WARNING_THRESHOLD,
    ANOMALY_REPORT_PATH,
    BUDGET_ALERTS_PATH,
    DATA_DRIFT_REPORT_PATH,
    FORECAST_PERFORMANCE_PATH,
    MAX_FEATURES_WITH_DRIFT,
    MONITORING_SUMMARY_PATH,
    WAPE_CRITICAL_THRESHOLD,
    WAPE_WARNING_THRESHOLD,
)
from src.utils.io import load_json, save_json


def evaluate_forecast_performance_status(performance_report: dict) -> str:
    wape = performance_report["wape"]

    if wape > WAPE_CRITICAL_THRESHOLD:
        return "critical"

    if wape >= WAPE_WARNING_THRESHOLD:
        return "warning"

    return "healthy"


def evaluate_anomaly_status(anomaly_report: dict) -> str:
    anomaly_rate = anomaly_report["anomaly_rate"]

    if anomaly_rate > ANOMALY_RATE_CRITICAL_THRESHOLD:
        return "critical"

    if anomaly_rate >= ANOMALY_RATE_WARNING_THRESHOLD:
        return "warning"

    return "healthy"


def evaluate_budget_status(budget_alerts: dict) -> str:
    return budget_alerts["alert_status"]


def evaluate_drift_status(drift_report: dict) -> str:
    if drift_report["features_with_drift"] > MAX_FEATURES_WITH_DRIFT:
        return "critical"

    if drift_report["drift_detected"]:
        return "warning"

    return "healthy"


def build_status_by_area(
    performance_report: dict,
    anomaly_report: dict,
    budget_alerts: dict,
    drift_report: dict,
) -> dict:
    return {
        "forecast_performance": evaluate_forecast_performance_status(
            performance_report
        ),
        "anomaly_detection": evaluate_anomaly_status(anomaly_report),
        "budget_alerts": evaluate_budget_status(budget_alerts),
        "data_drift": evaluate_drift_status(drift_report),
    }


def calculate_overall_status(status_by_area: dict) -> str:
    if "critical" in status_by_area.values():
        return "critical"

    if "warning" in status_by_area.values():
        return "warning"

    return "healthy"


def should_recommend_retraining(status_by_area: dict) -> bool:
    if status_by_area["data_drift"] == "critical":
        return True

    if (
        status_by_area["forecast_performance"] == "critical"
        and status_by_area["data_drift"] != "healthy"
    ):
        return True

    if (
        status_by_area["forecast_performance"] == "critical"
        and status_by_area["anomaly_detection"] == "critical"
    ):
        return True

    return False


def generate_main_reason(
    overall_status: str,
    status_by_area: dict,
    retraining_recommended: bool,
) -> str:
    if (
        status_by_area["budget_alerts"] == "critical"
        and status_by_area["data_drift"] == "healthy"
    ):
        return "Budget risk is critical, but no data drift was detected."

    if status_by_area["data_drift"] == "critical":
        return "Data drift is critical and model retraining should be reviewed."

    if status_by_area["forecast_performance"] == "critical":
        return "Forecast performance degraded beyond acceptable threshold."

    if retraining_recommended:
        return "Model retraining should be reviewed based on monitoring signals."

    if overall_status == "healthy":
        return "System is healthy across performance, anomaly, budget and drift checks."

    return "System requires attention based on monitoring signals."


def generate_alert_reasons(
    status_by_area: dict,
    performance_report: dict,
    anomaly_report: dict,
    budget_alerts: dict,
    drift_report: dict,
) -> list[str]:
    reasons = []

    if status_by_area["forecast_performance"] == "warning":
        reasons.append("Forecast WAPE is in warning range.")

    if status_by_area["forecast_performance"] == "critical":
        reasons.append("Forecast WAPE exceeded critical threshold.")

    if status_by_area["anomaly_detection"] == "warning":
        reasons.append("Anomaly rate is in warning range.")

    if status_by_area["anomaly_detection"] == "critical":
        reasons.append("Anomaly rate exceeded critical threshold.")

    if status_by_area["budget_alerts"] == "warning":
        reasons.append("Budget alert status is warning.")

    if status_by_area["budget_alerts"] == "critical":
        reasons.append("Budget alert status is critical.")

    if status_by_area["data_drift"] == "warning":
        reasons.append("Data drift was detected.")

    if status_by_area["data_drift"] == "critical":
        reasons.append("Data drift exceeded critical threshold.")

    if performance_report["cost_bias"] == "underestimated":
        reasons.append("Model is underestimating total cloud cost.")

    if performance_report["cost_bias"] == "overestimated":
        reasons.append("Model is overestimating total cloud cost.")

    if anomaly_report.get("critical_anomalies", 0) > 0:
        reasons.append("Critical cost anomalies were detected.")

    return reasons


def generate_recommended_actions(
    status_by_area: dict,
    performance_report: dict,
    retraining_recommended: bool,
) -> list[str]:
    actions = []

    if status_by_area["budget_alerts"] == "critical":
        actions.append("Investigate high-risk services and projects.")
        actions.append("Prioritize optimization for top predicted cost drivers.")

    elif status_by_area["budget_alerts"] == "warning":
        actions.append("Review budget usage for medium and high-risk groups.")

    if status_by_area["anomaly_detection"] in ["warning", "critical"]:
        actions.append("Review anomaly records with critical severity.")

    if performance_report["cost_bias"] == "underestimated":
        actions.append(
            "Monitor model bias because forecasts are underestimating costs."
        )

    elif performance_report["cost_bias"] == "overestimated":
        actions.append(
            "Monitor model bias because forecasts are overestimating costs."
        )

    if retraining_recommended:
        actions.append("Start model retraining review process.")

    elif status_by_area["data_drift"] == "healthy":
        actions.append(
            "No immediate retraining required because data drift was not detected."
        )

    return actions


def build_performance_summary(performance_report: dict) -> dict:
    return {
        "wape": performance_report["wape"],
        "mape": performance_report["mape"],
        "r2_score": performance_report["r2_score"],
        "cost_bias": performance_report["cost_bias"],
        "total_actual_cost": performance_report["total_actual_cost"],
        "total_predicted_cost": performance_report["total_predicted_cost"],
        "total_cost_difference": performance_report["total_cost_difference"],
    }


def build_anomaly_summary(anomaly_report: dict) -> dict:
    return {
        "anomaly_rate": anomaly_report["anomaly_rate"],
        "anomalies_detected": anomaly_report["anomalies_detected"],
        "critical_anomalies": anomaly_report["critical_anomalies"],
        "total_anomaly_cost_impact": anomaly_report[
            "total_anomaly_cost_impact"
        ],
    }


def build_budget_summary(budget_alerts: dict) -> dict:
    return {
        "alert_status": budget_alerts["alert_status"],
        "high_budget_risk_count": budget_alerts["summary"]["count_high"],
        "medium_budget_risk_count": budget_alerts["summary"]["count_medium"],
        "low_budget_risk_count": budget_alerts["summary"]["count_low"],
        "high_budget_risk_rate": budget_alerts["summary"]["high_rate"],
        "predicted_total_cost": budget_alerts["summary"]["total_cost"],
    }


def build_drift_summary(drift_report: dict) -> dict:
    return {
        "drift_detected": drift_report["drift_detected"],
        "features_checked": drift_report["features_checked"],
        "features_with_drift": drift_report["features_with_drift"],
        "features_with_drift_names": drift_report[
            "features_with_drift_names"
        ],
    }


def generate_monitoring_summary(
    performance_report: dict,
    anomaly_report: dict,
    budget_alerts: dict,
    drift_report: dict,
) -> dict:
    status_by_area = build_status_by_area(
        performance_report=performance_report,
        anomaly_report=anomaly_report,
        budget_alerts=budget_alerts,
        drift_report=drift_report,
    )

    overall_status = calculate_overall_status(status_by_area)
    retraining_recommended = should_recommend_retraining(status_by_area)

    main_reason = generate_main_reason(
        overall_status=overall_status,
        status_by_area=status_by_area,
        retraining_recommended=retraining_recommended,
    )

    alert_reasons = generate_alert_reasons(
        status_by_area=status_by_area,
        performance_report=performance_report,
        anomaly_report=anomaly_report,
        budget_alerts=budget_alerts,
        drift_report=drift_report,
    )

    recommended_actions = generate_recommended_actions(
        status_by_area=status_by_area,
        performance_report=performance_report,
        retraining_recommended=retraining_recommended,
    )

    return {
        "overall_status": overall_status,
        "retraining_recommended": retraining_recommended,
        "main_reason": main_reason,
        "status_by_area": status_by_area,
        "performance_summary": build_performance_summary(performance_report),
        "anomaly_summary": build_anomaly_summary(anomaly_report),
        "budget_summary": build_budget_summary(budget_alerts),
        "drift_summary": build_drift_summary(drift_report),
        "alert_reasons": alert_reasons,
        "recommended_actions": recommended_actions,
    }


def print_monitoring_summary(summary: dict) -> None:
    print("Resumo de monitoramento gerado com sucesso.")
    print(f"\nStatus geral: {summary['overall_status']}")
    print(f"Retreinamento recomendado: {summary['retraining_recommended']}")
    print(f"Motivo principal: {summary['main_reason']}")

    print("\nStatus por área:")
    for area, status in summary["status_by_area"].items():
        print(f"- {area}: {status}")

    print("\nMotivos:")
    for reason in summary["alert_reasons"]:
        print(f"- {reason}")

    print("\nAções recomendadas:")
    for action in summary["recommended_actions"]:
        print(f"- {action}")


def run_alert_rules_step() -> dict:
    forecast_performance = load_json(FORECAST_PERFORMANCE_PATH)
    anomaly_report = load_json(ANOMALY_REPORT_PATH)
    budget_alerts = load_json(BUDGET_ALERTS_PATH)
    data_drift = load_json(DATA_DRIFT_REPORT_PATH)

    summary = generate_monitoring_summary(
        performance_report=forecast_performance,
        anomaly_report=anomaly_report,
        budget_alerts=budget_alerts,
        drift_report=data_drift,
    )

    save_json(summary, MONITORING_SUMMARY_PATH)

    print_monitoring_summary(summary)
    print(f"\nRelatório salvo em: {MONITORING_SUMMARY_PATH}")

    return summary


if __name__ == "__main__":
    run_alert_rules_step()