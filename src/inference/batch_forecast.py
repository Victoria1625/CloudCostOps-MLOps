import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from src.config import (
    FORECAST_PREDICTIONS_PATH,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    MODEL_PATH,
    PRODUCTION_DATA_PATH,
)
from src.utils.io import load_csv, load_model, save_csv


def classify_budget_risk(ratio: float) -> str:
    """
    Classifica o risco de orçamento com base no consumo previsto.
    """

    if ratio >= 1.70:
        return "high"

    if ratio >= 1.00:
        return "medium"

    return "low"


def recommend_action(risk: str) -> str:
    """
    Recomenda uma ação operacional com base no risco previsto.
    """

    if risk == "high":
        return "Investigate cost spike and optimize resources"

    if risk == "medium":
        return "Review budget usage"

    return "Continue monitoring"


def generate_forecast(df: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    """
    Gera previsões de custo cloud para a base de produção simulada.
    """

    df = df.copy()

    feature_columns = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

    X = df[feature_columns]

    predictions = model.predict(X)

    predictions = np.maximum(predictions, 0)

    df["predicted_daily_cost"] = predictions

    df["predicted_budget_consumption_ratio"] = (
        df["predicted_daily_cost"] / df["daily_budget_allocated"]
    )

    df["predicted_budget_risk"] = df["predicted_budget_consumption_ratio"].apply(
        classify_budget_risk
    )

    df["recommended_action"] = df["predicted_budget_risk"].apply(
        recommend_action
    )

    return df


def print_forecast_summary(df: pd.DataFrame) -> None:
    """
    Exibe resumo das previsões geradas.
    """

    print("Forecast batch gerado com sucesso.")
    print(f"Linhas previstas: {df.shape[0]}")
    print(f"Custo previsto total: {df['predicted_daily_cost'].sum():,.2f}")
    print(f"Custo previsto médio: {df['predicted_daily_cost'].mean():,.2f}")

    print("\nDistribuição de risco previsto:")
    print(df["predicted_budget_risk"].value_counts())


def run_batch_forecast() -> pd.DataFrame:
    """
    Executa a inferência batch em produção simulada.
    """

    print("Iniciando batch forecast...")

    df = load_csv(PRODUCTION_DATA_PATH)

    model = load_model(MODEL_PATH)

    forecast_df = generate_forecast(
        df=df,
        model=model,
    )

    save_csv(forecast_df, FORECAST_PREDICTIONS_PATH)

    print_forecast_summary(forecast_df)
    print(f"\nPrevisões salvas em: {FORECAST_PREDICTIONS_PATH}")

    return forecast_df


if __name__ == "__main__":
    run_batch_forecast()