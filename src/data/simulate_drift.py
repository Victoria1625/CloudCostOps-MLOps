import numpy as np
import pandas as pd

from src.config import (
    DRIFTED_PRODUCTION_DATA_PATH,
    PRODUCTION_DATA_PATH,
    RANDOM_STATE,
)
from src.utils.io import load_csv, save_csv


def increase_cost_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simula aumento relevante no padrão de custo histórico.
    """

    drifted_df = df.copy()

    cost_columns = [
        "lag_1_cost",
        "lag_7_cost",
        "lag_14_cost",
        "rolling_mean_7",
        "rolling_mean_14",
    ]

    for column in cost_columns:
        if column in drifted_df.columns:
            drifted_df[column] = drifted_df[column] * 1.55

    if "rolling_std_7" in drifted_df.columns:
        drifted_df["rolling_std_7"] = drifted_df["rolling_std_7"] * 1.35

    if "cost_growth_1d" in drifted_df.columns:
        drifted_df["cost_growth_1d"] = drifted_df["cost_growth_1d"] + 0.45

    if "cost_growth_7d" in drifted_df.columns:
        drifted_df["cost_growth_7d"] = drifted_df["cost_growth_7d"] + 0.55

    return drifted_df


def shift_categorical_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simula mudança na distribuição de categorias importantes.
    """

    drifted_df = df.copy()
    rng = np.random.default_rng(RANDOM_STATE)

    row_count = len(drifted_df)

    if "service" in drifted_df.columns:
        service_drift_mask = rng.random(row_count) < 0.45
        drifted_df.loc[service_drift_mask, "service"] = "SageMaker"

    if "resource_type" in drifted_df.columns:
        resource_drift_mask = rng.random(row_count) < 0.45
        drifted_df.loc[resource_drift_mask, "resource_type"] = "ml"

    if "environment" in drifted_df.columns:
        environment_drift_mask = rng.random(row_count) < 0.55
        drifted_df.loc[environment_drift_mask, "environment"] = "prod"

    if "region" in drifted_df.columns:
        region_drift_mask = rng.random(row_count) < 0.35
        drifted_df.loc[region_drift_mask, "region"] = "us-west-2"

    if "operational_event" in drifted_df.columns:
        event_drift_mask = rng.random(row_count) < 0.40
        drifted_df.loc[
            event_drift_mask,
            "operational_event",
        ] = "ml_training_experiment_spike"

    return drifted_df


def simulate_production_drift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica drift numérico e categórico na base de produção.
    """

    drifted_df = df.copy()

    drifted_df = increase_cost_features(drifted_df)
    drifted_df = shift_categorical_distribution(drifted_df)

    return drifted_df


def print_drift_simulation_summary(
    original_df: pd.DataFrame,
    drifted_df: pd.DataFrame,
) -> None:
    print("Simulação de drift concluída com sucesso.")
    print(f"\nLinhas: {len(drifted_df)}")
    print(f"Colunas: {len(drifted_df.columns)}")

    if "lag_1_cost" in original_df.columns:
        original_mean = original_df["lag_1_cost"].mean()
        drifted_mean = drifted_df["lag_1_cost"].mean()

        print("\nComparação de custo histórico:")
        print(f"lag_1_cost médio original: {original_mean:,.2f}")
        print(f"lag_1_cost médio driftado: {drifted_mean:,.2f}")

    if "service" in drifted_df.columns:
        print("\nDistribuição de service após drift:")
        print(drifted_df["service"].value_counts(normalize=True).head(5))

    if "environment" in drifted_df.columns:
        print("\nDistribuição de environment após drift:")
        print(drifted_df["environment"].value_counts(normalize=True))


def run_drift_simulation() -> pd.DataFrame:
    print("Iniciando simulação de drift...")

    production_df = load_csv(PRODUCTION_DATA_PATH)

    drifted_df = simulate_production_drift(production_df)

    save_csv(drifted_df, DRIFTED_PRODUCTION_DATA_PATH)

    print_drift_simulation_summary(
        original_df=production_df,
        drifted_df=drifted_df,
    )

    print(f"\nBase driftada salva em: {DRIFTED_PRODUCTION_DATA_PATH}")

    return drifted_df


if __name__ == "__main__":
    run_drift_simulation()