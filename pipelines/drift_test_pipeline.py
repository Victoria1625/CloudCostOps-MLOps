from src.config import (
    DRIFTED_DATA_DRIFT_REPORT_PATH,
    DRIFTED_PRODUCTION_DATA_PATH,
)
from src.data.simulate_drift import run_drift_simulation
from src.monitoring.detect_drift import run_drift_detection_step


def run_drift_test_pipeline() -> None:
    print("Iniciando pipeline de teste de drift...")

    run_drift_simulation()

    run_drift_detection_step(
        production_path=DRIFTED_PRODUCTION_DATA_PATH,
        output_path=DRIFTED_DATA_DRIFT_REPORT_PATH,
    )

    print("\nPipeline de teste de drift concluído com sucesso.")


if __name__ == "__main__":
    run_drift_test_pipeline()