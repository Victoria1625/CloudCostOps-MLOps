from src.training.train_model import run_training_step
from src.training.evaluate_model import run_evaluation_step
from src.training.backtesting import run_backtesting_step

def run_training_pipeline() -> None:
    print("Iniciando pipeline de treinamento...")

    run_training_step()
    run_evaluation_step()
    run_backtesting_step()
    print("\nPipeline de treinamento concluído com sucesso.")


if __name__ == "__main__":
    run_training_pipeline()