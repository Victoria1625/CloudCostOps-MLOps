from src.data.generate_dataset import run_dataset_generation
from src.data.validate_data import run_data_validation
from src.features.build_features import run_feature_engineering
from src.data.split_data import run_data_split


def run_data_pipeline() -> None:
    print("Iniciando pipeline de dados...")

    run_dataset_generation()
    run_data_validation()
    run_feature_engineering()
    run_data_split()

    print("\nPipeline de dados concluído com sucesso.")


if __name__ == "__main__":
    run_data_pipeline()