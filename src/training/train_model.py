import pandas as pd
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    TARGET_COLUMN,
    MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_PATH,
    TRAIN_DATA_PATH,
    RANDOM_STATE,
)
from src.utils.io import load_csv, save_model


def build_preprocessor() -> ColumnTransformer:
    """
    Cria o pré-processamento para features numéricas e categóricas.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, MODEL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, MODEL_CATEGORICAL_FEATURES),
        ]
    )

    return preprocessor


def build_model() -> XGBRegressor:
    """
    Cria o modelo de regressão para previsão de custo cloud.
    """

    model = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return model


def build_training_pipeline() -> Pipeline:
    """
    Junta o pré-processamento e o modelo em um único pipeline.
    """

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", build_model()),
        ]
    )

    return pipeline


def train_model(df: pd.DataFrame) -> Pipeline:
    """
    Treina o pipeline completo.
    """

    X = df[MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    pipeline = build_training_pipeline()

    pipeline.fit(X, y)

    return pipeline


def run_training_step() -> Pipeline:
    """
    Executa o treino e salva o modelo treinado.
    """

    print("Iniciando treinamento do modelo...")

    df = load_csv(TRAIN_DATA_PATH)

    pipeline = train_model(df)

    save_model(pipeline, MODEL_PATH)

    print("Treinamento concluído com sucesso.")
    print(f"Modelo salvo em: {MODEL_PATH}")
    print(f"Linhas usadas no treino: {df.shape[0]}")
    print(f"Features numéricas: {len(MODEL_NUMERIC_FEATURES)}")
    print(f"Features categóricas: {len(MODEL_CATEGORICAL_FEATURES)}")

    return pipeline


if __name__ == "__main__":
    run_training_step()