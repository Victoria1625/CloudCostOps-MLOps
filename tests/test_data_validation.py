import pandas as pd
import pytest

from src.config import REQUIRED_COLUMNS
from src.data.validate_data import (
    validate_anomaly_flag,
    validate_budget_risk,
    validate_cloud_cost_dataset,
    validate_date_column,
    validate_duplicates,
    validate_missing_values,
    validate_non_negative_columns,
    validate_not_empty,
    validate_required_columns,
    validate_target_column,
    validate_waste_risk,
)


def build_valid_dataset() -> pd.DataFrame:
    data = {}

    for column in REQUIRED_COLUMNS:
        data[column] = [1, 2]

    df = pd.DataFrame(data)

    df["date"] = ["2026-01-01", "2026-01-02"]
    df["daily_cost"] = [100.0, 120.0]
    df["budget_risk"] = ["low", "medium"]
    df["waste_risk"] = ["low", "high"]
    df["cost_anomaly_flag"] = [0, 1]

    return df


def test_validate_not_empty_passes_with_rows():
    df = build_valid_dataset()

    validate_not_empty(df)


def test_validate_not_empty_raises_for_empty_dataset():
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="dataset está vazio"):
        validate_not_empty(df)


def test_validate_required_columns_passes_with_all_required_columns():
    df = build_valid_dataset()

    validate_required_columns(df)


def test_validate_required_columns_raises_when_column_is_missing():
    df = build_valid_dataset().drop(columns=[REQUIRED_COLUMNS[0]])

    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        validate_required_columns(df)


def test_validate_missing_values_raises_when_null_exists():
    df = build_valid_dataset()
    df.loc[0, "daily_cost"] = None

    with pytest.raises(ValueError, match="valores nulos"):
        validate_missing_values(df)


def test_validate_duplicates_raises_when_duplicate_rows_exist():
    df = build_valid_dataset()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="linhas duplicadas"):
        validate_duplicates(df)


def test_validate_date_column_raises_for_invalid_date():
    df = build_valid_dataset()
    df.loc[0, "date"] = "invalid-date"

    with pytest.raises(ValueError, match="coluna de data possui valores inválidos"):
        validate_date_column(df)


def test_validate_target_column_raises_for_negative_cost():
    df = build_valid_dataset()
    df.loc[0, "daily_cost"] = -10.0

    with pytest.raises(ValueError, match="valores negativos"):
        validate_target_column(df)


def test_validate_target_column_raises_for_zero_cost():
    df = build_valid_dataset()
    df.loc[0, "daily_cost"] = 0.0

    with pytest.raises(ValueError, match="valores zerados"):
        validate_target_column(df)


def test_validate_non_negative_columns_raises_for_negative_values():
    df = build_valid_dataset()
    df.loc[0, "monthly_budget"] = -1.0

    with pytest.raises(ValueError, match="valores negativos"):
        validate_non_negative_columns(df)


def test_validate_budget_risk_raises_for_invalid_value():
    df = build_valid_dataset()
    df.loc[0, "budget_risk"] = "extreme"

    with pytest.raises(ValueError, match="Valores inválidos em budget_risk"):
        validate_budget_risk(df)


def test_validate_waste_risk_raises_for_invalid_value():
    df = build_valid_dataset()
    df.loc[0, "waste_risk"] = "extreme"

    with pytest.raises(ValueError, match="Valores inválidos em waste_risk"):
        validate_waste_risk(df)


def test_validate_anomaly_flag_raises_for_invalid_value():
    df = build_valid_dataset()
    df.loc[0, "cost_anomaly_flag"] = 2

    with pytest.raises(ValueError, match="Valores inválidos em cost_anomaly_flag"):
        validate_anomaly_flag(df)


def test_validate_cloud_cost_dataset_passes_with_valid_dataset():
    df = build_valid_dataset()

    validate_cloud_cost_dataset(df)