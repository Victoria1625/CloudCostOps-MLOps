import numpy as np
import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
    DATE_COLUMN,
    ID_COLUMNS,
    MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
)
from src.utils.io import load_csv, save_csv


GROUP_COLUMNS = [
    "team",
    "project",
    "service",
    "environment",
    "region",
]


def prepare_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converte a coluna de data para datetime e ordena o dataset.
    """

    df = df.copy()

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])

    df = df.sort_values(
        by=GROUP_COLUMNS + [DATE_COLUMN],
    ).reset_index(drop=True)

    return df


def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria features de atraso do custo por grupo operacional.
    """

    df = df.copy()

    grouped = df.groupby(GROUP_COLUMNS, observed=True)[TARGET_COLUMN]

    df["lag_1_cost"] = grouped.shift(1)
    df["lag_7_cost"] = grouped.shift(7)
    df["lag_14_cost"] = grouped.shift(14)

    return df


def create_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria médias e desvio padrão móveis usando apenas valores anteriores.
    """

    df = df.copy()

    grouped = df.groupby(GROUP_COLUMNS, observed=True)[TARGET_COLUMN]

    df["rolling_mean_7"] = grouped.transform(
        lambda series: series.shift(1).rolling(window=7, min_periods=1).mean()
    )

    df["rolling_mean_14"] = grouped.transform(
        lambda series: series.shift(1).rolling(window=14, min_periods=1).mean()
    )

    df["rolling_std_7"] = grouped.transform(
        lambda series: series.shift(1).rolling(window=7, min_periods=2).std()
    )

    return df


def create_growth_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria variações percentuais usando apenas custos passados.
    """

    df = df.copy()

    grouped = df.groupby(GROUP_COLUMNS, observed=True)[TARGET_COLUMN]

    lag_2_cost = grouped.shift(2)

    df["cost_growth_1d"] = (
        (df["lag_1_cost"] - lag_2_cost) / lag_2_cost
    )

    df["cost_growth_7d"] = (
        (df["lag_1_cost"] - df["lag_7_cost"]) / df["lag_7_cost"]
    )

    df["cost_growth_1d"] = df["cost_growth_1d"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df["cost_growth_7d"] = df["cost_growth_7d"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return df

def create_budget_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria features auxiliares relacionadas a orçamento sem usar target futuro.
    """

    df = df.copy()

    df["budget_available_ratio"] = (
        df["daily_budget_allocated"] / df["monthly_budget"]
    )

    df["budget_available_ratio"] = df["budget_available_ratio"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Executa todas as etapas de feature engineering.
    """

    df = prepare_date_column(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_growth_features(df)
    df = create_budget_features(df)

    df[DATE_COLUMN] = df[DATE_COLUMN].dt.strftime("%Y-%m-%d")

    return df


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separa X e y para treinamento.
    """

    columns_to_drop = [
        TARGET_COLUMN,
        "gross_cost",
        "budget_consumption_ratio",
        "budget_risk",
        "cost_anomaly_flag",
        "anomaly_type",
    ]

    columns_to_drop += [column for column in ID_COLUMNS if column in df.columns]

    existing_columns_to_drop = [
        column for column in columns_to_drop if column in df.columns
    ]

    X = df.drop(columns=existing_columns_to_drop)
    y = df[TARGET_COLUMN]

    return X, y


def get_model_feature_columns() -> list[str]:
    """
    Retorna a lista de features que devem ser usadas pelo modelo.
    """

    extra_features = [
        "budget_available_ratio",
    ]

    return MODEL_NUMERIC_FEATURES + extra_features + MODEL_CATEGORICAL_FEATURES


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Seleciona apenas as colunas usadas pelo modelo.
    """

    feature_columns = get_model_feature_columns()

    available_columns = [
        column for column in feature_columns if column in df.columns
    ]

    return df[available_columns]


def run_feature_engineering() -> pd.DataFrame:
    """
    Carrega o dataset bruto, cria features e salva a base processada.
    """

    print("Iniciando feature engineering...")

    df = load_csv(RAW_DATA_PATH)

    df_features = build_features(df)

    save_csv(df_features, PROCESSED_DATA_PATH)

    print("Feature engineering concluído com sucesso.")
    print(f"Arquivo salvo em: {PROCESSED_DATA_PATH}")
    print(f"Linhas: {df_features.shape[0]}")
    print(f"Colunas: {df_features.shape[1]}")

    print("\nFeatures temporais criadas:")
    print(
        [
            "lag_1_cost",
            "lag_7_cost",
            "lag_14_cost",
            "rolling_mean_7",
            "rolling_mean_14",
            "rolling_std_7",
            "cost_growth_1d",
            "cost_growth_7d",
            "budget_available_ratio",
        ]
    )

    print("\nValores nulos nas features temporais:")
    temporal_columns = [
        "lag_1_cost",
        "lag_7_cost",
        "lag_14_cost",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_std_7",
        "cost_growth_1d",
        "cost_growth_7d",
    ]

    print(df_features[temporal_columns].isnull().sum())

    return df_features


if __name__ == "__main__":
    run_feature_engineering()