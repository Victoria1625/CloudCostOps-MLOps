from src.monitoring.forecast_performance import run_forecast_performance_step
from src.monitoring.detect_anomalies import run_anomaly_detection_step
from src.monitoring.budget_alerts import run_budget_alerts_step
from src.monitoring.detect_drift import run_drift_detection_step
from src.monitoring.alert_rules import run_alert_rules_step
from src.monitoring.retraining_trigger import run_retraining_trigger_step
from src.registry.model_metadata import run_model_metadata_step
from src.tracking.mlflow_tracker import run_mlflow_tracking_step

def run_monitoring_pipeline() -> None:
    print("Iniciando pipeline de monitoramento...")

    run_forecast_performance_step()
    run_anomaly_detection_step()
    run_budget_alerts_step()
    run_drift_detection_step()
    run_alert_rules_step()
    run_retraining_trigger_step()
    run_model_metadata_step()
    run_mlflow_tracking_step()
    
    print("\nPipeline de monitoramento concluído com sucesso.")


if __name__ == "__main__":
    run_monitoring_pipeline()