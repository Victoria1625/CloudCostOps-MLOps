from datetime import datetime

from src.config import (
    METRICS_PATH,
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
from src.utils.io import load_json, save_json


def build_feature_metadata() -> dict:
    return {
        "numeric_features": MODEL_NUMERIC_FEATURES,
        "categorical_features": MODEL_CATEGORICAL_FEATURES,
    }


def build_evaluation_metadata(metrics_report: dict) -> dict:
    return {
        "mae": float(metrics_report["mae"]),
        "rmse": float(metrics_report["rmse"]),
        "mape": float(metrics_report["mape"]),
        "wape": float(metrics_report["wape"]),
        "smape": float(metrics_report["smape"]),
        "r2_score": float(metrics_report["r2_score"]),
    }


def build_monitoring_metadata(
    monitoring_summary: dict,
    retraining_decision: dict,
) -> dict:
    return {
        "overall_status": monitoring_summary["overall_status"],
        "main_reason": monitoring_summary["main_reason"],
        "retraining_required": retraining_decision["retraining_required"],
        "recommended_next_step": retraining_decision["recommended_next_step"],
    }


def build_model_metadata(
    metrics_report: dict,
    monitoring_summary: dict,
    retraining_decision: dict,
) -> dict:
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "model_type": MODEL_TYPE,
        "model_status": MODEL_STATUS,
        "model_artifact_path": str(MODEL_PATH),
        "target_column": TARGET_COLUMN,
        "features": build_feature_metadata(),
        "evaluation_metrics": build_evaluation_metadata(metrics_report),
        "monitoring_status": build_monitoring_metadata(
            monitoring_summary=monitoring_summary,
            retraining_decision=retraining_decision,
        ),
        "created_at": datetime.now().isoformat(),
    }


def print_model_metadata_summary(metadata: dict) -> None:
    print("Metadados do modelo gerados com sucesso.")
    print(f"\nModelo: {metadata['model_name']}")
    print(f"Versão: {metadata['model_version']}")
    print(f"Tipo: {metadata['model_type']}")
    print(f"Status: {metadata['model_status']}")
    print(f"Target: {metadata['target_column']}")

    print("\nMétricas principais:")
    print(f"WAPE: {metadata['evaluation_metrics']['wape']:.4f}")
    print(f"MAPE: {metadata['evaluation_metrics']['mape']:.4f}")
    print(f"R²: {metadata['evaluation_metrics']['r2_score']:.4f}")

    print("\nMonitoramento:")
    print(f"Status geral: {metadata['monitoring_status']['overall_status']}")
    print(
        "Retreinamento obrigatório: "
        f"{metadata['monitoring_status']['retraining_required']}"
    )
    print(f"Motivo: {metadata['monitoring_status']['main_reason']}")


def run_model_metadata_step() -> dict:
    metrics_report = load_json(METRICS_PATH)
    monitoring_summary = load_json(MONITORING_SUMMARY_PATH)
    retraining_decision = load_json(RETRAINING_DECISION_PATH)

    metadata = build_model_metadata(
        metrics_report=metrics_report,
        monitoring_summary=monitoring_summary,
        retraining_decision=retraining_decision,
    )

    save_json(metadata, MODEL_METADATA_PATH)

    print_model_metadata_summary(metadata)
    print(f"\nMetadados salvos em: {MODEL_METADATA_PATH}")

    return metadata


if __name__ == "__main__":
    run_model_metadata_step()