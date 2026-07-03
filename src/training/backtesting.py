from typing import List

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from src.config import (
    BACKTESTING_REPORT_PATH,
    DATE_COLUMN,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
)
from src.training.evaluate_model import calculate_smape, calculate_wape
from src.training.train_model import train_model
from src.utils.io import load_csv, save_csv


def prepare_backtesting_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara a base para backtesting temporal.
    """

    df = df.copy()

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])

    df = df.sort_values(by=DATE_COLUMN).reset_index(drop=True)

    df["year_month"] = df[DATE_COLUMN].dt.to_period("M")

    return df


def get_validation_months(df: pd.DataFrame) -> List[pd.Period]:
    """
    Retorna os meses usados como validação.

    Regra:
    - pula os primeiros 6 meses para garantir histórico mínimo
    - remove o último mês, que será usado como produção simulada
    """

    months = sorted(df["year_month"].unique())

    validation_months = months[6:-1]

    return validation_months


def calculate_backtest_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:
    """
    Calcula métricas de regressão para uma janela de backtesting.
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
        "rows_evaluated": int(len(y_true)),
    }

    return metrics


def run_single_backtest(
    df: pd.DataFrame,
    validation_month: pd.Period,
) -> dict:
    """
    Executa uma rodada de backtesting.

    Para o mês validado:
    - treino usa apenas meses anteriores
    - teste usa apenas o mês atual
    """

    train_df = df[df["year_month"] < validation_month].copy()
    test_df = df[df["year_month"] == validation_month].copy()

    model = train_model(train_df)

    X_test = test_df[MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES]
    y_true = test_df[TARGET_COLUMN]

    y_pred = model.predict(X_test)
    y_pred = np.maximum(y_pred, 0)

    metrics = calculate_backtest_metrics(
        y_true=y_true,
        y_pred=y_pred,
    )

    metrics["validation_month"] = str(validation_month)
    metrics["train_rows"] = int(train_df.shape[0])
    metrics["test_rows"] = int(test_df.shape[0])
    metrics["train_start_date"] = str(train_df[DATE_COLUMN].min().date())
    metrics["train_end_date"] = str(train_df[DATE_COLUMN].max().date())
    metrics["test_start_date"] = str(test_df[DATE_COLUMN].min().date())
    metrics["test_end_date"] = str(test_df[DATE_COLUMN].max().date())

    return metrics


def run_backtesting(
    df: pd.DataFrame,
    validation_months: List[pd.Period],
) -> pd.DataFrame:
    """
    Executa backtesting para todos os meses de validação.
    """

    results = []

    for validation_month in validation_months:
        print(f"Rodando backtesting para: {validation_month}")

        metrics = run_single_backtest(
            df=df,
            validation_month=validation_month,
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    return results_df


def print_backtesting_summary(results_df: pd.DataFrame) -> None:
    """
    Exibe resumo geral do backtesting.
    """

    print("\nBacktesting concluído com sucesso.")
    print(f"Janelas avaliadas: {results_df.shape[0]}")
    print(f"WAPE médio: {results_df['wape'].mean():.4f}")
    print(f"MAPE médio: {results_df['mape'].mean():.4f}")
    print(f"MAE médio: {results_df['mae'].mean():.2f}")
    print(f"RMSE médio: {results_df['rmse'].mean():.2f}")
    print(f"R² médio: {results_df['r2_score'].mean():.4f}")

    print("\nMelhor mês por WAPE:")
    best_month = results_df.sort_values("wape").iloc[0]
    print(f"{best_month['validation_month']} | WAPE: {best_month['wape']:.4f}")

    print("\nPior mês por WAPE:")
    worst_month = results_df.sort_values("wape", ascending=False).iloc[0]
    print(f"{worst_month['validation_month']} | WAPE: {worst_month['wape']:.4f}")


def run_backtesting_step() -> pd.DataFrame:
    """
    Executa o processo completo de backtesting.
    """

    print("Iniciando backtesting temporal...")

    df = load_csv(PROCESSED_DATA_PATH)

    df = prepare_backtesting_data(df)

    validation_months = get_validation_months(df)

    results_df = run_backtesting(
        df=df,
        validation_months=validation_months,
    )

    save_csv(results_df, BACKTESTING_REPORT_PATH)

    print_backtesting_summary(results_df)
    print(f"\nRelatório salvo em: {BACKTESTING_REPORT_PATH}")

    return results_df


if __name__ == "__main__":
    run_backtesting_step()