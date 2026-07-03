import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def ensure_directory(path: Path) -> None:
    """
    Garante que o diretório existe antes de salvar arquivos.
    """

    path.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> pd.DataFrame:
    """
    Carrega um arquivo CSV.
    """

    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """
    Salva um DataFrame em CSV.
    """

    ensure_directory(path.parent)
    df.to_csv(path, index=False)


def load_json(path: Path) -> dict[str, Any]:
    """
    Carrega um arquivo JSON.
    """

    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict[str, Any], path: Path) -> None:
    """
    Salva um dicionário em JSON.
    """

    ensure_directory(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def save_model(model: Any, path: Path) -> None:
    """
    Salva um modelo com joblib.
    """

    ensure_directory(path.parent)
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """
    Carrega um modelo salvo com joblib.
    """

    if not path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {path}")

    return joblib.load(path)