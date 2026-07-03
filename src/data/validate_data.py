import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    DATE_COLUMN,
    NON_NEGATIVE_COLUMNS,
)
from src.utils.io import load_csv


VALID_BUDGET_RISK_VALUES = {"low", "medium", "high"}
VALID_WASTE_RISK_VALUES = {"low", "medium", "high"}
VALID_ANOMALY_FLAGS = {0, 1}


def validate_not_empty(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("O dataset está vazio.")


def validate_required_columns(df: pd.DataFrame) -> None:
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing_columns}")


def validate_missing_values(df: pd.DataFrame) -> None:
    missing_values = df.isnull().sum()
    columns_with_missing = missing_values[missing_values > 0]

    if not columns_with_missing.empty:
        raise ValueError(
            f"Existem valores nulos no dataset: {columns_with_missing.to_dict()}"
        )


def validate_duplicates(df: pd.DataFrame) -> None:
    duplicated_rows = df.duplicated().sum()

    if duplicated_rows > 0:
        raise ValueError(f"Existem {duplicated_rows} linhas duplicadas no dataset.")


def validate_date_column(df: pd.DataFrame) -> None:
    try:
        pd.to_datetime(df[DATE_COLUMN], format="%Y-%m-%d", errors="raise")
    except Exception as error:
        raise ValueError(f"A coluna de data possui valores inválidos: {error}") from error

def validate_target_column(df: pd.DataFrame) -> None:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Coluna target ausente: {TARGET_COLUMN}")

    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError("A coluna daily_cost possui valores negativos.")

    if (df[TARGET_COLUMN] == 0).any():
        raise ValueError("A coluna daily_cost possui valores zerados.")


def validate_non_negative_columns(df: pd.DataFrame) -> None:
    invalid_columns = {}

    for column in NON_NEGATIVE_COLUMNS:
        if column in df.columns:
            negative_count = (df[column] < 0).sum()

            if negative_count > 0:
                invalid_columns[column] = int(negative_count)

    if invalid_columns:
        raise ValueError(
            f"Existem valores negativos em colunas que deveriam ser não negativas: "
            f"{invalid_columns}"
        )


def validate_budget_risk(df: pd.DataFrame) -> None:
    invalid_values = set(df["budget_risk"].unique()) - VALID_BUDGET_RISK_VALUES

    if invalid_values:
        raise ValueError(f"Valores inválidos em budget_risk: {invalid_values}")


def validate_waste_risk(df: pd.DataFrame) -> None:
    invalid_values = set(df["waste_risk"].unique()) - VALID_WASTE_RISK_VALUES

    if invalid_values:
        raise ValueError(f"Valores inválidos em waste_risk: {invalid_values}")


def validate_anomaly_flag(df: pd.DataFrame) -> None:
    invalid_values = set(df["cost_anomaly_flag"].unique()) - VALID_ANOMALY_FLAGS

    if invalid_values:
        raise ValueError(f"Valores inválidos em cost_anomaly_flag: {invalid_values}")


def validate_cloud_cost_dataset(df: pd.DataFrame) -> None:
    validate_not_empty(df)
    validate_required_columns(df)
    validate_missing_values(df)
    validate_duplicates(df)
    validate_date_column(df)
    validate_target_column(df)
    validate_non_negative_columns(df)
    validate_budget_risk(df)
    validate_waste_risk(df)
    validate_anomaly_flag(df)


def print_validation_summary(df: pd.DataFrame) -> None:
    print("Validação concluída com sucesso.")
    print(f"Linhas: {df.shape[0]}")
    print(f"Colunas: {df.shape[1]}")
    print(f"Período: {df[DATE_COLUMN].min()} até {df[DATE_COLUMN].max()}")
    print(f"Custo total: {df[TARGET_COLUMN].sum():,.2f}")
    print(f"Custo médio por linha: {df[TARGET_COLUMN].mean():,.2f}")
    print(f"Anomalias simuladas: {df['cost_anomaly_flag'].sum()}")
    print("\nDistribuição de budget_risk:")
    print(df["budget_risk"].value_counts())
    print("\nDistribuição de waste_risk:")
    print(df["waste_risk"].value_counts())


def run_data_validation() -> pd.DataFrame:
    print("Iniciando validação do dataset...")

    df = load_csv(RAW_DATA_PATH)

    validate_cloud_cost_dataset(df)

    print_validation_summary(df)

    return df


if __name__ == "__main__":
    run_data_validation()