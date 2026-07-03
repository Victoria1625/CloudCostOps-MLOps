import pandas as pd

from src.config import (
    CATEGORICAL_DRIFT_THRESHOLD,
    DATA_DRIFT_REPORT_PATH,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    NUMERIC_DRIFT_THRESHOLD,
    PRODUCTION_DATA_PATH,
    TRAIN_DATA_PATH,
    DRIFTED_PRODUCTION_DATA_PATH,
    DRIFTED_DATA_DRIFT_REPORT_PATH,
)
from src.utils.io import load_csv, save_json


def calculate_numeric_drift(
    train_series: pd.Series,
    production_series: pd.Series,
    column: str,
) -> dict:
    """
    Calcula drift numérico comparando a média do treino com a média da produção.
    """

    train_mean = float(train_series.mean())
    production_mean = float(production_series.mean())

    if train_mean == 0:
        relative_difference = 0.0 if production_mean == 0 else 1.0
    else:
        relative_difference = abs(production_mean - train_mean) / abs(train_mean)

    drift_detected = relative_difference > NUMERIC_DRIFT_THRESHOLD

    return {
        "feature": column,
        "type": "numeric",
        "train_mean": train_mean,
        "production_mean": production_mean,
        "relative_difference": float(relative_difference),
        "threshold": NUMERIC_DRIFT_THRESHOLD,
        "drift_detected": bool(drift_detected),
    }


def calculate_categorical_drift(
    train_series: pd.Series,
    production_series: pd.Series,
    column: str,
) -> dict:
    """
    Calcula drift categórico comparando a distribuição percentual das categorias.
    """

    train_distribution = train_series.value_counts(normalize=True)
    production_distribution = production_series.value_counts(normalize=True)

    distribution_difference = (
        train_distribution
        .subtract(production_distribution, fill_value=0)
        .abs()
    )

    max_difference = float(distribution_difference.max())

    drift_detected = max_difference > CATEGORICAL_DRIFT_THRESHOLD

    return {
        "feature": column,
        "type": "categorical",
        "max_distribution_difference": max_difference,
        "threshold": CATEGORICAL_DRIFT_THRESHOLD,
        "drift_detected": bool(drift_detected),
        "top_train_categories": train_distribution.head(5).to_dict(),
        "top_production_categories": production_distribution.head(5).to_dict(),
    }


def detect_drift(
    train_df: pd.DataFrame,
    production_df: pd.DataFrame,
) -> dict:
    """
    Detecta drift comparando features do treino com features da produção simulada.
    """

    numeric_results = []
    categorical_results = []

    for column in MODEL_NUMERIC_FEATURES:
        if column in train_df.columns and column in production_df.columns:
            result = calculate_numeric_drift(
                train_series=train_df[column],
                production_series=production_df[column],
                column=column,
            )

            numeric_results.append(result)

    for column in MODEL_CATEGORICAL_FEATURES:
        if column in train_df.columns and column in production_df.columns:
            result = calculate_categorical_drift(
                train_series=train_df[column],
                production_series=production_df[column],
                column=column,
            )

            categorical_results.append(result)

    all_results = numeric_results + categorical_results

    features_with_drift = [
        result["feature"]
        for result in all_results
        if result["drift_detected"]
    ]

    report = {
        "drift_detected": len(features_with_drift) > 0,
        "features_checked": int(len(all_results)),
        "features_with_drift": int(len(features_with_drift)),
        "numeric_features_checked": int(len(numeric_results)),
        "categorical_features_checked": int(len(categorical_results)),
        "numeric_drift": numeric_results,
        "categorical_drift": categorical_results,
        "features_with_drift_names": features_with_drift,
    }

    return report


def print_drift_summary(report: dict) -> None:
    """
    Exibe resumo do drift no terminal.
    """

    print("Detecção de drift concluída com sucesso.")
    print(f"Drift detectado: {report['drift_detected']}")
    print(f"Features avaliadas: {report['features_checked']}")
    print(f"Features com drift: {report['features_with_drift']}")

    print("\nFeatures com drift:")
    print(report["features_with_drift_names"])


def run_drift_detection_step(
    production_path=PRODUCTION_DATA_PATH,
    output_path=DATA_DRIFT_REPORT_PATH,
) -> dict:
    """
    Executa a detecção de drift entre treino e uma base de produção.
    Por padrão, usa a produção normal.
    Também pode receber uma produção driftada para testes.
    """

    print("Iniciando detecção de drift...")

    train_df = load_csv(TRAIN_DATA_PATH)
    production_df = load_csv(production_path)

    report = detect_drift(
        train_df=train_df,
        production_df=production_df,
    )

    save_json(report, output_path)

    print_drift_summary(report)
    print(f"\nRelatório salvo em: {output_path}")

    return report


if __name__ == "__main__":
    run_drift_detection_step()