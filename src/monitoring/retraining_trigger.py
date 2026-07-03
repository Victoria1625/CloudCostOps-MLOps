from src.config import MONITORING_SUMMARY_PATH, RETRAINING_DECISION_PATH
from src.utils.io import load_json, save_json


def build_triggered_by(monitoring_summary: dict) -> list[str]:
    triggered_by = []
    status_by_area = monitoring_summary["status_by_area"]

    if status_by_area["data_drift"] == "critical":
        triggered_by.append("critical data drift")

    if status_by_area["forecast_performance"] == "critical":
        triggered_by.append("critical forecast performance")

    if status_by_area["anomaly_detection"] == "critical":
        triggered_by.append("critical anomaly rate")

    return triggered_by


def build_blocked_by(monitoring_summary: dict) -> list[str]:
    blocked_by = []
    status_by_area = monitoring_summary["status_by_area"]

    if status_by_area["data_drift"] == "healthy":
        blocked_by.append("data_drift is healthy")

    if status_by_area["forecast_performance"] != "critical":
        blocked_by.append("forecast_performance is not critical")

    if status_by_area["anomaly_detection"] != "critical":
        blocked_by.append("anomaly_detection is not critical")

    return blocked_by


def generate_decision_reason(retraining_required: bool) -> str:
    if retraining_required:
        return (
            "Retraining is recommended because monitoring signals reached "
            "critical thresholds."
        )

    return (
        "No immediate retraining required because data drift was not detected "
        "and forecast performance is not critical."
    )


def generate_recommended_next_step(
    monitoring_summary: dict,
    retraining_required: bool,
) -> str:
    status_by_area = monitoring_summary["status_by_area"]

    if retraining_required:
        return (
            "Start model retraining process and compare the new model against "
            "the current production model."
        )

    if status_by_area["budget_alerts"] == "critical":
        return "Investigate budget risk and cost anomalies before retraining."

    if monitoring_summary["overall_status"] == "healthy":
        return "Continue regular monitoring."

    return "Continue monitoring model performance, anomalies, budget risk and drift."


def build_retraining_decision(monitoring_summary: dict) -> dict:
    retraining_required = monitoring_summary["retraining_recommended"]

    triggered_by = build_triggered_by(monitoring_summary)
    blocked_by = build_blocked_by(monitoring_summary)

    return {
        "retraining_required": retraining_required,
        "decision_reason": generate_decision_reason(retraining_required),
        "overall_status": monitoring_summary["overall_status"],
        "triggered_by": triggered_by,
        "blocked_by": blocked_by,
        "recommended_next_step": generate_recommended_next_step(
            monitoring_summary=monitoring_summary,
            retraining_required=retraining_required,
        ),
    }


def print_retraining_decision(retraining_decision: dict) -> None:
    print("Decisão de retreinamento gerada com sucesso.")
    print(f"\nRetreinamento obrigatório: {retraining_decision['retraining_required']}")
    print(f"Status geral: {retraining_decision['overall_status']}")
    print(f"Motivo: {retraining_decision['decision_reason']}")

    print("\nSinais que acionaram retreinamento:")
    for item in retraining_decision["triggered_by"]:
        print(f"- {item}")

    print("\nSinais que bloqueiam retreinamento imediato:")
    for item in retraining_decision["blocked_by"]:
        print(f"- {item}")

    print(f"\nPróximo passo: {retraining_decision['recommended_next_step']}")


def run_retraining_trigger_step() -> dict:
    monitoring_summary = load_json(MONITORING_SUMMARY_PATH)

    retraining_decision = build_retraining_decision(monitoring_summary)

    save_json(retraining_decision, RETRAINING_DECISION_PATH)

    print_retraining_decision(retraining_decision)
    print(f"\nRelatório salvo em: {RETRAINING_DECISION_PATH}")

    return retraining_decision


if __name__ == "__main__":
    run_retraining_trigger_step()