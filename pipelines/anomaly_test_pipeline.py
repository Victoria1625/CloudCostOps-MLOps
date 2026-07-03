from src.monitoring.detect_anomalies import run_anomaly_detection_step
from src.monitoring.budget_alerts import run_budget_alerts_step
from src.monitoring.alert_rules import run_alert_rules_step
from src.monitoring.retraining_trigger import run_retraining_trigger_step


def run_anomaly_test_pipeline() -> None:
    print("Iniciando pipeline de teste de anomalias...")

    run_anomaly_detection_step()
    run_budget_alerts_step()
    run_alert_rules_step()
    run_retraining_trigger_step()

    print("\nPipeline de teste de anomalias concluído com sucesso.")


if __name__ == "__main__":
    run_anomaly_test_pipeline()