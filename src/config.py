from pathlib import Path


# =========================
# Diretórios principais
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PRODUCTION_DATA_DIR = DATA_DIR / "production"
PREDICTIONS_DATA_DIR = DATA_DIR / "predictions"

MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR = BASE_DIR / "reports"
MODEL_METRICS_DIR = REPORTS_DIR / "model_metrics"
DRIFT_REPORTS_DIR = REPORTS_DIR / "drift_reports"
ANOMALY_REPORTS_DIR = REPORTS_DIR / "anomaly_reports"
MONITORING_REPORTS_DIR = REPORTS_DIR / "monitoring"


# =========================
# Arquivos de dados
# =========================

RAW_DATA_PATH = RAW_DATA_DIR / "cloud_costs.csv"

PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "cloud_costs_processed.csv"

TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"

PRODUCTION_DATA_PATH = PRODUCTION_DATA_DIR / "production_batch.csv"
PRODUCTION_GROUND_TRUTH_PATH = PRODUCTION_DATA_DIR / "production_ground_truth.csv"
DRIFTED_PRODUCTION_DATA_PATH = PRODUCTION_DATA_DIR / "production_batch_drifted.csv"

FORECAST_PREDICTIONS_PATH = PREDICTIONS_DATA_DIR / "cloud_cost_forecast.csv"


# =========================
# Artefatos de modelo
# =========================

MODEL_PATH = MODELS_DIR / "cloud_cost_forecaster.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

MODEL_NAME = "cloud_cost_forecaster"
MODEL_VERSION = "v1.0.0"
MODEL_TYPE = "XGBoostRegressor"
MODEL_STATUS = "production_candidate"


# =========================
# Relatórios de treino e avaliação
# =========================

METRICS_PATH = MODEL_METRICS_DIR / "metrics.json"
BACKTESTING_REPORT_PATH = MODEL_METRICS_DIR / "backtesting_report.csv"
MODEL_COMPARISON_PATH = MODEL_METRICS_DIR / "model_comparison.json"


# =========================
# Relatórios de produção simulada
# =========================

FORECAST_PERFORMANCE_PATH = MODEL_METRICS_DIR / "forecast_performance.json"
MONITORING_SUMMARY_PATH = MONITORING_REPORTS_DIR / "monitoring_summary.json"
DRIFTED_MONITORING_SUMMARY_PATH = MONITORING_REPORTS_DIR / "monitoring_summary_drifted.json"


# =========================
# Relatórios de drift e anomalia
# =========================

DATA_DRIFT_REPORT_PATH = DRIFT_REPORTS_DIR / "data_drift_report.json"
DRIFTED_DATA_DRIFT_REPORT_PATH = DRIFT_REPORTS_DIR / "data_drift_report_drifted.json"

ANOMALY_REPORT_PATH = ANOMALY_REPORTS_DIR / "anomaly_report.json"
ANOMALY_PREDICTIONS_PATH = ANOMALY_REPORTS_DIR / "anomaly_predictions.csv"

BUDGET_ALERTS_PATH = MONITORING_REPORTS_DIR / "budget_alerts.json"


# =========================
# Relatórios de decisão de retreinamento
# =========================

RETRAINING_DECISION_PATH = MONITORING_REPORTS_DIR / "retraining_decision.json"
DRIFTED_RETRAINING_DECISION_PATH = MONITORING_REPORTS_DIR / "retraining_decision_drifted.json"


# =========================
# Configurações do modelo
# =========================

TARGET_COLUMN = "daily_cost"
DATE_COLUMN = "date"

RANDOM_STATE = 42

TEST_MONTHS = 2
PRODUCTION_MONTHS = 1

FORECAST_HORIZON_DAYS = 7


# =========================
# Configurações de métricas
# =========================

WAPE_WARNING_THRESHOLD = 0.15
WAPE_CRITICAL_THRESHOLD = 0.25

MAPE_WARNING_THRESHOLD = 0.20
MAPE_CRITICAL_THRESHOLD = 0.35


# =========================
# Configurações de anomalia
# =========================

ANOMALY_COST_RATIO_THRESHOLD = 1.30
ANOMALY_Z_SCORE_THRESHOLD = 3.0

ANOMALY_RATE_WARNING_THRESHOLD = 0.05
ANOMALY_RATE_CRITICAL_THRESHOLD = 0.10


# =========================
# Configurações de orçamento
# =========================

BUDGET_MEDIUM_RISK_RATIO = 1.00
BUDGET_HIGH_RISK_RATIO = 1.70

HIGH_BUDGET_RISK_WARNING_COUNT = 3
HIGH_BUDGET_RISK_CRITICAL_COUNT = 5


# =========================
# Configurações de drift
# =========================

NUMERIC_DRIFT_THRESHOLD = 0.30
CATEGORICAL_DRIFT_THRESHOLD = 0.15
MAX_FEATURES_WITH_DRIFT = 5


# =========================
# Colunas esperadas no dataset bruto
# =========================

REQUIRED_COLUMNS = [
    "date",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "service",
    "resource_type",
    "team",
    "project",
    "environment",
    "region",
    "cost_center",
    "business_unit",
    "owner",
    "usage_quantity",
    "unit_price",
    "gross_cost",
    "discount_rate",
    "commitment_coverage",
    "daily_cost",
    "monthly_budget",
    "daily_budget_allocated",
    "budget_consumption_ratio",
    "budget_risk",
    "deployment_count",
    "autoscaling_events",
    "active_users",
    "data_processed_gb",
    "compute_hours",
    "storage_gb",
    "network_gb",
    "request_count_million",
    "gpu_hours",
    "idle_resource_pct",
    "rightsizing_score",
    "waste_risk",
    "carbon_estimate_kg",
    "operational_event",
    "cost_anomaly_flag",
    "anomaly_type",
]

# =========================
# Colunas que não devem ir para o modelo
# =========================

ID_COLUMNS = [
    "date",
]


# =========================
# Features numéricas base
# =========================

NUMERIC_FEATURES = [
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "usage_quantity",
    "unit_price",
    "discount_rate",
    "commitment_coverage",
    "monthly_budget",
    "deployment_count",
    "autoscaling_events",
    "active_users",
    "data_processed_gb",
    "compute_hours",
    "storage_gb",
    "network_gb",
    "request_count_million",
    "gpu_hours",
    "idle_resource_pct",
    "rightsizing_score",
    "carbon_estimate_kg",
]

# =========================
# Features temporais criadas depois
# =========================

TIME_SERIES_FEATURES = [
    "lag_1_cost",
    "lag_7_cost",
    "lag_14_cost",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
    "cost_growth_1d",
    "cost_growth_7d",
]


# =========================
# Features categóricas
# =========================

CATEGORICAL_FEATURES = [
    "service",
    "resource_type",
    "team",
    "project",
    "environment",
    "region",
    "cost_center",
    "business_unit",
    "owner",
    "waste_risk",
    "operational_event",
]

# =========================
# Features finais do modelo
# =========================

MODEL_NUMERIC_FEATURES = [
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "monthly_budget",
    "daily_budget_allocated",
    "budget_available_ratio",
    "lag_1_cost",
    "lag_7_cost",
    "lag_14_cost",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
    "cost_growth_1d",
    "cost_growth_7d",
]


MODEL_CATEGORICAL_FEATURES = [
    "service",
    "resource_type",
    "team",
    "project",
    "environment",
    "region",
    "cost_center",
    "business_unit",
    "owner",
    "operational_event",
]

# =========================
# Colunas que não devem ter valores negativos
# =========================

NON_NEGATIVE_COLUMNS = [
    "usage_quantity",
    "unit_price",
    "gross_cost",
    "discount_rate",
    "commitment_coverage",
    "daily_cost",
    "monthly_budget",
    "daily_budget_allocated",
    "budget_consumption_ratio",
    "deployment_count",
    "autoscaling_events",
    "active_users",
    "data_processed_gb",
    "compute_hours",
    "storage_gb",
    "network_gb",
    "request_count_million",
    "gpu_hours",
    "idle_resource_pct",
    "rightsizing_score",
    "carbon_estimate_kg",
]

# =========================
# Configurações do MLflow
# =========================

MLFLOW_TRACKING_DB_PATH = BASE_DIR / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = BASE_DIR / "mlruns"

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_TRACKING_DB_PATH.as_posix()}"
MLFLOW_ARTIFACT_LOCATION = MLFLOW_ARTIFACTS_DIR.as_uri()

MLFLOW_EXPERIMENT_NAME = "CloudCostOps - Cloud Cost Forecasting"
MLFLOW_RUN_NAME = "xgboost_cloud_cost_forecasting"
MLFLOW_MODEL_ARTIFACT_NAME = "cloud_cost_forecasting_pipeline"