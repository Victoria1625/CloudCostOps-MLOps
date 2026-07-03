from src.inference.batch_forecast import run_batch_forecast


def run_forecasting_pipeline() -> None:
    print("Iniciando pipeline de previsão...")

    run_batch_forecast()
    print("\nPipeline de previsão concluído com sucesso.")


if __name__ == "__main__":
    run_forecasting_pipeline()