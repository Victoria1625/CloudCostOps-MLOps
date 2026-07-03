import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from src.config import (
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    MODEL_PATH,
    METRICS_PATH,
    TARGET_COLUMN,
    TEST_DATA_PATH,
)
from src.utils.io import load_csv, load_model, save_json


def calculate_wape(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """
    Calcula WAPE: erro absoluto total dividido pelo custo real total.
    """

    denominator = np.sum(np.abs(y_true))

    if denominator == 0:
        return 0.0

    return float(np.sum(np.abs(y_true - y_pred)) / denominator)


def calculate_smape(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """
    Calcula SMAPE: erro percentual simétrico médio.
    """

    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    diff = np.abs(y_true - y_pred)

    smape_values = np.where(
        denominator == 0,
        0,
        diff / denominator,
    )

    return float(np.mean(smape_values))


def calculate_regression_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:
    """
    Calcula métricas de regressão/forecasting.
    """

    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "wape": calculate_wape(y_true, y_pred),
        "smape": calculate_smape(y_true, y_pred),
        "r2_score": float(r2_score(y_true, y_pred)),
        "total_actual_cost": float(np.sum(y_true)),
        "total_predicted_cost": float(np.sum(y_pred)),
        "mean_actual_cost": float(np.mean(y_true)),
        "mean_predicted_cost": float(np.mean(y_pred)),
        "rows_evaluated": int(len(y_true)),
    }

    return metrics


def evaluate_model(df: pd.DataFrame, model: Pipeline) -> dict:
    """
    Avalia o modelo na base de teste.
    """

    X = df[MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES]
    y_true = df[TARGET_COLUMN]

    y_pred = model.predict(X)

    # Custo cloud não pode ser negativo.
    y_pred = np.maximum(y_pred, 0)

    metrics = calculate_regression_metrics(
        y_true=y_true,
        y_pred=y_pred,
    )

    return metrics


def print_metrics_summary(metrics: dict) -> None:
    """
    Exibe as principais métricas no terminal.
    """

    print("Avaliação concluída com sucesso.")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"MAPE: {metrics['mape']:.4f}")
    print(f"WAPE: {metrics['wape']:.4f}")
    print(f"SMAPE: {metrics['smape']:.4f}")
    print(f"R²: {metrics['r2_score']:.4f}")
    print(f"Linhas avaliadas: {metrics['rows_evaluated']}")


def run_evaluation_step() -> dict:
    """
    Carrega o modelo treinado, avalia na base de teste e salva as métricas.
    """

    print("Iniciando avaliação do modelo...")

    df = load_csv(TEST_DATA_PATH)
    model = load_model(MODEL_PATH)

    metrics = evaluate_model(df, model)

    save_json(metrics, METRICS_PATH)

    print_metrics_summary(metrics)
    print(f"Métricas salvas em: {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    run_evaluation_step()