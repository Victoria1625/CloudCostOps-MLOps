import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    PRODUCTION_DATA_PATH,
    PRODUCTION_GROUND_TRUTH_PATH,
    DATE_COLUMN,
    TARGET_COLUMN,
)
from src.utils.io import load_csv, save_csv


def prepare_temporal_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converte a coluna de data para datetime e ordena a base.
    """

    df = df.copy()

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])

    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

    return df


def split_temporal_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Separa os dados em treino, teste e produção simulada.

    Regra:
    - último mês da base: produção
    - dois meses anteriores: teste
    - restante: treino
    """

    max_date = df[DATE_COLUMN].max()

    production_start_date = max_date.replace(day=1)

    test_start_date = production_start_date - pd.DateOffset(months=2)

    train_df = df[df[DATE_COLUMN] < test_start_date].copy()

    test_df = df[
        (df[DATE_COLUMN] >= test_start_date)
        & (df[DATE_COLUMN] < production_start_date)
    ].copy()

    production_df = df[df[DATE_COLUMN] >= production_start_date].copy()

    return train_df, test_df, production_df


def create_production_batch(production_df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria a base de produção sem o target.

    Essa base simula os dados novos que chegam para previsão,
    quando ainda não sabemos o custo real.
    """

    production_batch_df = production_df.drop(columns=[TARGET_COLUMN])

    return production_batch_df


def save_split_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    production_batch_df: pd.DataFrame,
    production_ground_truth_df: pd.DataFrame,
) -> None:
    """
    Salva as bases separadas.
    """

    save_csv(train_df, TRAIN_DATA_PATH)
    save_csv(test_df, TEST_DATA_PATH)
    save_csv(production_batch_df, PRODUCTION_DATA_PATH)
    save_csv(production_ground_truth_df, PRODUCTION_GROUND_TRUTH_PATH)


def print_split_summary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    production_df: pd.DataFrame,
) -> None:
    """
    Mostra um resumo do split temporal.
    """

    print("Split temporal concluído com sucesso.")
    print(f"Treino: {train_df.shape[0]} linhas")
    print(f"Teste: {test_df.shape[0]} linhas")
    print(f"Produção simulada: {production_df.shape[0]} linhas")

    print("\nPeríodos:")
    print(f"Treino: {train_df[DATE_COLUMN].min()} até {train_df[DATE_COLUMN].max()}")
    print(f"Teste: {test_df[DATE_COLUMN].min()} até {test_df[DATE_COLUMN].max()}")
    print(
        f"Produção: {production_df[DATE_COLUMN].min()} até "
        f"{production_df[DATE_COLUMN].max()}"
    )


def run_data_split() -> None:
    """
    Executa o split temporal completo.
    """

    print("Iniciando split temporal dos dados...")

    df = load_csv(PROCESSED_DATA_PATH)

    df = prepare_temporal_data(df)

    train_df, test_df, production_df = split_temporal_data(df)

    production_batch_df = create_production_batch(production_df)

    save_split_data(
        train_df=train_df,
        test_df=test_df,
        production_batch_df=production_batch_df,
        production_ground_truth_df=production_df,
    )

    print_split_summary(
        train_df=train_df,
        test_df=test_df,
        production_df=production_df,
    )


if __name__ == "__main__":
    run_data_split()