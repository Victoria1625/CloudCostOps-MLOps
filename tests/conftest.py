import pandas as pd
import pytest


@pytest.fixture
def sample_monitoring_summary_no_retraining() -> dict:
    return {
        "overall_status": "critical",
        "retraining_recommended": False,
        "main_reason": "Budget risk is critical, but no data drift was detected.",
        "status_by_area": {
            "forecast_performance": "warning",
            "anomaly_detection": "warning",
            "budget_alerts": "critical",
            "data_drift": "healthy",
        },
    }


@pytest.fixture
def sample_monitoring_summary_with_retraining() -> dict:
    return {
        "overall_status": "critical",
        "retraining_recommended": True,
        "main_reason": "Data drift is critical and model retraining should be reviewed.",
        "status_by_area": {
            "forecast_performance": "critical",
            "anomaly_detection": "warning",
            "budget_alerts": "warning",
            "data_drift": "critical",
        },
    }


@pytest.fixture
def sample_budget_forecast_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-06-01", "2026-06-01", "2026-06-02", "2026-06-02"],
            "team": ["Data Platform", "Risk Analytics", "Data Platform", "Operations"],
            "project": ["Data Lake", "Fraud Detection", "Analytics Core", "Cost Governance"],
            "service": ["S3", "SageMaker", "Glue", "RDS"],
            "environment": ["prod", "prod", "dev", "prod"],
            "region": ["us-east-1", "us-east-1", "sa-east-1", "us-west-2"],
            "predicted_daily_cost": [90.0, 180.0, 120.0, 250.0],
            "daily_budget_allocated": [100.0, 100.0, 100.0, 100.0],
            "predicted_budget_consumption_ratio": [0.90, 1.80, 1.20, 2.50],
            "predicted_budget_risk": ["low", "high", "medium", "high"],
            "recommended_action": [
                "Continue monitoring",
                "Investigate cost spike and optimize resources",
                "Review budget usage",
                "Investigate cost spike and optimize resources",
            ],
        }
    )


@pytest.fixture
def sample_anomaly_merged_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-06-01", "2026-06-01", "2026-06-02"],
            "team": ["Data Platform", "Risk Analytics", "Operations"],
            "project": ["Data Lake", "Fraud Detection", "Cost Governance"],
            "service": ["S3", "SageMaker", "RDS"],
            "environment": ["prod", "prod", "prod"],
            "region": ["us-east-1", "us-east-1", "us-west-2"],
            "daily_cost": [100.0, 250.0, 400.0],
            "predicted_daily_cost": [95.0, 150.0, 180.0],
            "predicted_budget_risk": ["low", "medium", "high"],
            "recommended_action": [
                "Continue monitoring",
                "Review budget usage",
                "Investigate cost spike and optimize resources",
            ],
        }
    )


@pytest.fixture
def sample_drift_train_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lag_1_cost": [100.0, 105.0, 110.0, 115.0],
            "rolling_mean_7": [100.0, 102.0, 104.0, 106.0],
            "service": ["S3", "S3", "Glue", "Glue"],
            "environment": ["prod", "prod", "dev", "dev"],
        }
    )


@pytest.fixture
def sample_drift_production_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lag_1_cost": [160.0, 170.0, 180.0, 190.0],
            "rolling_mean_7": [155.0, 165.0, 175.0, 185.0],
            "service": ["SageMaker", "SageMaker", "S3", "SageMaker"],
            "environment": ["prod", "prod", "prod", "prod"],
        }
    )

@pytest.fixture
def sample_cost_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=20, freq="D"),
            "team": ["Data Platform"] * 20,
            "project": ["Data Lake"] * 20,
            "service": ["S3"] * 20,
            "environment": ["prod"] * 20,
            "region": ["us-east-1"] * 20,
            "daily_cost": [
                100.0,
                105.0,
                110.0,
                120.0,
                115.0,
                130.0,
                140.0,
                135.0,
                150.0,
                160.0,
                155.0,
                165.0,
                170.0,
                180.0,
                175.0,
                190.0,
                200.0,
                195.0,
                210.0,
                220.0,
            ],
            "monthly_budget": [3000.0] * 20,
            "daily_budget_allocated": [100.0] * 20,
        }
    )