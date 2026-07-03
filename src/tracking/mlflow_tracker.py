import mlflow
import mlflow.sklearn
from src.config import (
    ANOMALY_REPORT_PATH,
    BACKTESTING_REPORT_PATH,
    BUDGET_ALERTS_PATH,
    DATA_DRIFT_REPORT_PATH,
    FORECAST_PERFORMANCE_PATH,
    METRICS_PATH,
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_ARTIFACTS_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_ARTIFACT_NAME,
    MLFLOW_RUN_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_METADATA_PATH,
    MODEL_NAME,
    MODEL_NUMERIC_FEATURES,
    MODEL_PATH,
    MODEL_STATUS,
    MODEL_TYPE,
    MODEL_VERSION,
    MONITORING_SUMMARY_PATH,
    RETRAINING_DECISION_PATH,
    TARGET_COLUMN,
)
from src.utils.io import load_json, load_model


def setup_mlflow() -> None:
    MLFLOW_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    client = mlflow.tracking.MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI
    )

    experiment = client.get_experiment_by_name(
        MLFLOW_EXPERIMENT_NAME
    )

    if experiment is None:
        client.create_experiment(
            name=MLFLOW_EXPERIMENT_NAME,
            artifact_location=MLFLOW_ARTIFACT_LOCATION,
        )

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def log_params() -> None:
    mlflow.log_param("model_name", MODEL_NAME)
    mlflow.log_param("model_version", MODEL_VERSION)
    mlflow.log_param("model_type", MODEL_TYPE)
    mlflow.log_param("model_status", MODEL_STATUS)
    mlflow.log_param("target_column", TARGET_COLUMN)
    mlflow.log_param("numeric_features_count", len(MODEL_NUMERIC_FEATURES))
    mlflow.log_param(
        "categorical_features_count",
        len(MODEL_CATEGORICAL_FEATURES),
    )
    mlflow.log_param(
        "total_features_count",
        len(MODEL_NUMERIC_FEATURES) + len(MODEL_CATEGORICAL_FEATURES),
    )


def log_metrics(metrics_report: dict) -> None:
    mlflow.log_metric("mae", float(metrics_report["mae"]))
    mlflow.log_metric("rmse", float(metrics_report["rmse"]))
    mlflow.log_metric("mape", float(metrics_report["mape"]))
    mlflow.log_metric("wape", float(metrics_report["wape"]))
    mlflow.log_metric("smape", float(metrics_report["smape"]))
    mlflow.log_metric("r2_score", float(metrics_report["r2_score"]))


def log_artifact_if_exists(path, artifact_path: str) -> None:
    if path.exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)
    else:
        print(f"Artefato não encontrado, ignorando: {path}")


def log_artifacts() -> None:
    log_artifact_if_exists(
        METRICS_PATH,
        artifact_path="reports/model_metrics",
    )
    log_artifact_if_exists(
        MODEL_METADATA_PATH,
        artifact_path="models/metadata",
    )
    log_artifact_if_exists(
        BACKTESTING_REPORT_PATH,
        artifact_path="reports/backtesting",
    )
    log_artifact_if_exists(
        MONITORING_SUMMARY_PATH,
        artifact_path="reports/monitoring",
    )
    log_artifact_if_exists(
        RETRAINING_DECISION_PATH,
        artifact_path="reports/monitoring",
    )
    log_artifact_if_exists(
        FORECAST_PERFORMANCE_PATH,
        artifact_path="reports/forecast_performance",
    )
    log_artifact_if_exists(
        ANOMALY_REPORT_PATH,
        artifact_path="reports/anomalies",
    )
    log_artifact_if_exists(
        BUDGET_ALERTS_PATH,
        artifact_path="reports/budget_alerts",
    )
    log_artifact_if_exists(
        DATA_DRIFT_REPORT_PATH,
        artifact_path="reports/drift",
    )


def log_trained_model(model) -> None:
    mlflow.sklearn.log_model(
        sk_model=model,
        name=MLFLOW_MODEL_ARTIFACT_NAME,
        skops_trusted_types=[
            "numpy.dtype",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBRegressor",
        ],
    )

def print_mlflow_run_info(run_info: dict) -> None:
    print("Run registrada no MLflow com sucesso.")
    print(f"\nRun ID: {run_info['run_id']}")
    print(f"Experiment ID: {run_info['experiment_id']}")
    print(f"Tracking URI: {run_info['tracking_uri']}")


def run_mlflow_tracking_step() -> dict:
    setup_mlflow()

    model = load_model(MODEL_PATH)
    metrics_report = load_json(METRICS_PATH)

    with mlflow.start_run(run_name=MLFLOW_RUN_NAME) as run:
        log_params()
        log_metrics(metrics_report)
        log_artifacts()
        log_trained_model(model)

        run_info = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "tracking_uri": MLFLOW_TRACKING_URI,
        }

    print_mlflow_run_info(run_info)

    return run_info


if __name__ == "__main__":
    run_mlflow_tracking_step()