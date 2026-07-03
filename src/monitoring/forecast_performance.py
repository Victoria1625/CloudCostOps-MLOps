import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from src.config import (
    FORECAST_PERFORMANCE_PATH,
    FORECAST_PREDICTIONS_PATH,
    PRODUCTION_GROUND_TRUTH_PATH,
)
from src.training.evaluate_model import calculate_smape, calculate_wape
from src.utils.io import load_csv, save_json


MERGE_KEYS = [
    "date",
    "team",
    "project",
    "service",
    "environment",
    "region",
]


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


def calculate_forecast_performance(
    df_merge: pd.DataFrame,
    forecast_rows: int,
    ground_truth_rows: int,
) -> dict:
    """
    Calcula métricas de performance do forecast em produção simulada.
    """

    y_true = df_merge["daily_cost"]
    y_pred = df_merge["predicted_daily_cost"]

    total_actual_cost = float(np.sum(y_true))
    total_predicted_cost = float(np.sum(y_pred))
    total_cost_difference = total_predicted_cost - total_actual_cost

    if total_cost_difference < 0:
        cost_bias = "underestimated"
    elif total_cost_difference > 0:
        cost_bias = "overestimated"
    else:
        cost_bias = "neutral"

    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "wape": calculate_wape(y_true, y_pred),
        "smape": calculate_smape(y_true, y_pred),
        "r2_score": float(r2_score(y_true, y_pred)),
        "total_actual_cost": total_actual_cost,
        "total_predicted_cost": total_predicted_cost,
        "total_cost_difference": total_cost_difference,
        "cost_bias": cost_bias,
        "forecast_rows": int(forecast_rows),
        "ground_truth_rows": int(ground_truth_rows),
        "merged_rows": int(len(df_merge)),
        "rows_evaluated": int(len(df_merge)),
    }

    return metrics


def print_performance_summary(metrics: dict) -> None:
    """
    Exibe as métricas no terminal.
    """

    print("Performance de produção calculada com sucesso.")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"MAPE: {metrics['mape']:.4f}")
    print(f"WAPE: {metrics['wape']:.4f}")
    print(f"SMAPE: {metrics['smape']:.4f}")
    print(f"R²: {metrics['r2_score']:.4f}")
    print(f"Custo real total: {metrics['total_actual_cost']:,.2f}")
    print(f"Custo previsto total: {metrics['total_predicted_cost']:,.2f}")
    print(f"Diferença total: {metrics['total_cost_difference']:,.2f}")
    print(f"Viés do modelo: {metrics['cost_bias']}")
    print(f"Linhas avaliadas: {metrics['rows_evaluated']}")


def run_forecast_performance_step() -> dict:
    """
    Executa o monitoramento de performance do forecast.
    """

    print("Iniciando cálculo de performance em produção simulada...")

    df_prediction = load_csv(FORECAST_PREDICTIONS_PATH)
    df_true = load_csv(PRODUCTION_GROUND_TRUTH_PATH)

    df_merge = merge_forecast_with_ground_truth(
        df_prediction=df_prediction,
        df_true=df_true,
    )

    metrics = calculate_forecast_performance(
        df_merge=df_merge,
        forecast_rows=df_prediction.shape[0],
        ground_truth_rows=df_true.shape[0],
    )

    save_json(metrics, FORECAST_PERFORMANCE_PATH)

    print_performance_summary(metrics)
    print(f"\nRelatório salvo em: {FORECAST_PERFORMANCE_PATH}")

    return metrics


if __name__ == "__main__":
    run_forecast_performance_step()