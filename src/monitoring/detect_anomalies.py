import numpy as np
import pandas as pd

from src.config import (
    ANOMALY_COST_RATIO_THRESHOLD,
    ANOMALY_PREDICTIONS_PATH,
    ANOMALY_REPORT_PATH,
    FORECAST_PREDICTIONS_PATH,
    PRODUCTION_GROUND_TRUTH_PATH,
)
from src.monitoring.forecast_performance import MERGE_KEYS
from src.utils.io import load_csv, save_csv, save_json


ANOMALY_WARNING_THRESHOLD = ANOMALY_COST_RATIO_THRESHOLD
ANOMALY_CRITICAL_THRESHOLD = 1.70


def merge_forecast_with_ground_truth(
    df_prediction: pd.DataFrame,
    df_true: pd.DataFrame,
) -> pd.DataFrame:
    """
    Junta previsões com valores reais da produção simulada.
    """

    df_merge = df_true.merge(
        df_prediction,
        on=MERGE_KEYS,
        suffixes=("_true", "_predicted"),
    )

    if df_merge.empty:
        raise ValueError("Merge entre forecast e ground truth retornou vazio.")

    return df_merge


def calculate_error_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria colunas de erro linha a linha.
    """

    df = df.copy()

    df["absolute_error"] = (
        df["daily_cost"] - df["predicted_daily_cost"]
    ).abs()

    df["percentage_error"] = np.where(
        df["daily_cost"] == 0,
        0,
        df["absolute_error"] / df["daily_cost"],
    )

    df["cost_ratio"] = np.where(
        df["predicted_daily_cost"] == 0,
        np.inf,
        df["daily_cost"] / df["predicted_daily_cost"],
    )

    df["cost_over_prediction"] = (
        df["daily_cost"] - df["predicted_daily_cost"]
    )

    return df


def classify_anomaly_severity(cost_ratio: float) -> str:
    """
    Classifica a severidade da anomalia com base no cost_ratio.
    """

    if cost_ratio < ANOMALY_WARNING_THRESHOLD:
        return "normal"

    if cost_ratio < ANOMALY_CRITICAL_THRESHOLD:
        return "warning"

    return "critical"


def detect_cost_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detecta anomalias quando o custo real fica muito acima do previsto.
    """

    df = df.copy()

    df["anomaly_detected"] = df["cost_ratio"] >= ANOMALY_WARNING_THRESHOLD

    df["anomaly_severity"] = df["cost_ratio"].apply(
        classify_anomaly_severity
    )

    return df


def generate_anomaly_report(df: pd.DataFrame) -> dict:
    """
    Gera um resumo das anomalias detectadas.
    """

    anomalies_df = df[df["anomaly_detected"]].copy()
    critical_df = df[df["anomaly_severity"] == "critical"].copy()

    total_rows = int(len(df))
    anomalies_detected = int(len(anomalies_df))
    critical_anomalies = int(len(critical_df))

    anomaly_rate = anomalies_detected / total_rows if total_rows > 0 else 0.0

    total_anomaly_cost_impact = float(
        anomalies_df["cost_over_prediction"].clip(lower=0).sum()
    )

    report = {
        "total_rows": total_rows,
        "anomalies_detected": anomalies_detected,
        "anomaly_rate": float(anomaly_rate),
        "critical_anomalies": critical_anomalies,
        "warning_anomalies": int(
            (df["anomaly_severity"] == "warning").sum()
        ),
        "normal_rows": int(
            (df["anomaly_severity"] == "normal").sum()
        ),
        "total_anomaly_cost_impact": total_anomaly_cost_impact,
        "mean_anomaly_cost_ratio": float(
            anomalies_df["cost_ratio"].mean()
        ) if not anomalies_df.empty else 0.0,
        "max_cost_ratio": float(df["cost_ratio"].replace(np.inf, np.nan).max()),
        "top_services_with_anomalies": (
            anomalies_df["service"]
            .value_counts()
            .head(5)
            .to_dict()
        ),
        "top_teams_with_anomalies": (
            anomalies_df["team"]
            .value_counts()
            .head(5)
            .to_dict()
        ),
    }

    return report


def select_anomaly_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Seleciona colunas relevantes para o relatório detalhado de anomalias.
    """

    output_columns = [
        "date",
        "team",
        "project",
        "service",
        "environment",
        "region",
        "daily_cost",
        "predicted_daily_cost",
        "absolute_error",
        "percentage_error",
        "cost_ratio",
        "cost_over_prediction",
        "anomaly_detected",
        "anomaly_severity",
        "budget_risk",
        "predicted_budget_risk",
        "recommended_action",
        "anomaly_type",
    ]

    available_columns = [
        column for column in output_columns if column in df.columns
    ]

    return df[available_columns]


def print_anomaly_summary(report: dict) -> None:
    """
    Exibe resumo das anomalias no terminal.
    """

    print("Detecção de anomalias concluída com sucesso.")
    print(f"Total de linhas: {report['total_rows']}")
    print(f"Anomalias detectadas: {report['anomalies_detected']}")
    print(f"Taxa de anomalia: {report['anomaly_rate']:.4f}")
    print(f"Anomalias críticas: {report['critical_anomalies']}")
    print(f"Impacto financeiro acima do previsto: {report['total_anomaly_cost_impact']:,.2f}")
    print(f"Maior cost_ratio: {report['max_cost_ratio']:.2f}")

    print("\nTop serviços com anomalias:")
    print(report["top_services_with_anomalies"])

    print("\nTop times com anomalias:")
    print(report["top_teams_with_anomalies"])


def run_anomaly_detection_step() -> dict:
    """
    Executa a detecção de anomalias em produção simulada.
    """

    print("Iniciando detecção de anomalias em produção simulada...")

    df_prediction = load_csv(FORECAST_PREDICTIONS_PATH)
    df_true = load_csv(PRODUCTION_GROUND_TRUTH_PATH)

    df_merge = merge_forecast_with_ground_truth(
        df_prediction=df_prediction,
        df_true=df_true,
    )

    df_errors = calculate_error_features(df_merge)

    df_anomalies = detect_cost_anomalies(df_errors)

    report = generate_anomaly_report(df_anomalies)

    anomaly_output_df = select_anomaly_output_columns(df_anomalies)

    save_csv(anomaly_output_df, ANOMALY_PREDICTIONS_PATH)
    save_json(report, ANOMALY_REPORT_PATH)

    print_anomaly_summary(report)
    print(f"\nCSV salvo em: {ANOMALY_PREDICTIONS_PATH}")
    print(f"Relatório salvo em: {ANOMALY_REPORT_PATH}")

    return report


if __name__ == "__main__":
    run_anomaly_detection_step()