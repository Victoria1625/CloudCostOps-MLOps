import pandas as pd

from src.config import (
    BUDGET_ALERTS_PATH,
    FORECAST_PREDICTIONS_PATH,
    HIGH_BUDGET_RISK_CRITICAL_COUNT,
    HIGH_BUDGET_RISK_WARNING_COUNT,
)
from src.utils.io import load_csv, save_json


def calculate_budget_risk_summary(df: pd.DataFrame) -> dict:
    """
    Calcula resumo dos riscos de orçamento previstos.
    """

    total_rows = int(len(df))

    count_low = int((df["predicted_budget_risk"] == "low").sum())
    count_medium = int((df["predicted_budget_risk"] == "medium").sum())
    count_high = int((df["predicted_budget_risk"] == "high").sum())

    high_rate = count_high / total_rows if total_rows > 0 else 0.0

    summary = {
        "total_rows": total_rows,
        "count_low": count_low,
        "count_medium": count_medium,
        "count_high": count_high,
        "high_rate": float(high_rate),
        "total_cost": float(df["predicted_daily_cost"].sum()),
        "mean_cost": float(df["predicted_daily_cost"].mean()),
    }

    return summary


def determine_budget_alert_status(high_count: int) -> str:
    """
    Define o status geral de alerta com base na quantidade de riscos high.
    """

    if high_count >= HIGH_BUDGET_RISK_CRITICAL_COUNT:
        return "critical"

    if high_count >= HIGH_BUDGET_RISK_WARNING_COUNT:
        return "warning"

    return "healthy"


def get_general_recommended_actions(status: str) -> list[str]:
    """
    Gera recomendações gerais com base no status do orçamento.
    """

    if status == "critical":
        return [
            "Review high-risk services immediately",
            "Prioritize optimization for top cost drivers",
            "Investigate teams and projects above budget threshold",
        ]

    if status == "warning":
        return [
            "Monitor budget risk closely",
            "Review medium and high-risk cost groups",
        ]

    return [
        "Continue monitoring predicted cloud costs",
    ]


def generate_budget_alerts(df: pd.DataFrame, summary: dict) -> dict:
    """
    Gera relatório consolidado de alertas de orçamento.
    """

    status = determine_budget_alert_status(summary["count_high"])

    report = {
        "alert_status": status,
        "summary": summary,
        "top_services_by_predicted_cost": (
            df.groupby("service")["predicted_daily_cost"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .to_dict()
        ),
        "top_teams_by_predicted_cost": (
            df.groupby("team")["predicted_daily_cost"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .to_dict()
        ),
        "top_projects_by_predicted_cost": (
            df.groupby("project")["predicted_daily_cost"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .to_dict()
        ),
        "top_recommended_actions": (
            df["recommended_action"]
            .value_counts()
            .head(5)
            .to_dict()
        ),
        "recommended_actions": get_general_recommended_actions(status),
    }

    return report


def print_budget_alert_summary(alerts: dict) -> None:
    """
    Exibe resumo dos alertas de orçamento no terminal.
    """

    summary = alerts["summary"]

    print("Alertas de orçamento gerados com sucesso.")
    print(f"\nStatus geral: {alerts['alert_status']}")

    print(f"\nTotal de linhas previstas: {summary['total_rows']}")
    print(f"Custo previsto total: {summary['total_cost']:,.2f}")
    print(f"Custo previsto médio: {summary['mean_cost']:,.2f}")

    print("\nDistribuição de risco previsto:")
    print(f"Low: {summary['count_low']}")
    print(f"Medium: {summary['count_medium']}")
    print(f"High: {summary['count_high']}")

    print(f"\nTaxa de alto risco: {summary['high_rate']:.4f}")

    print("\nTop serviços por custo previsto:")
    print(alerts["top_services_by_predicted_cost"])

    print("\nTop times por custo previsto:")
    print(alerts["top_teams_by_predicted_cost"])

    print("\nTop projetos por custo previsto:")
    print(alerts["top_projects_by_predicted_cost"])

    print("\nAções recomendadas gerais:")
    for action in alerts["recommended_actions"]:
        print(f"- {action}")


def run_budget_alerts_step() -> dict:
    """
    Executa a geração dos alertas de orçamento.
    """

    print("Iniciando geração de alertas de orçamento...")

    df = load_csv(FORECAST_PREDICTIONS_PATH)

    summary = calculate_budget_risk_summary(df)

    report = generate_budget_alerts(
        df=df,
        summary=summary,
    )

    save_json(report, BUDGET_ALERTS_PATH)

    print_budget_alert_summary(report)
    print(f"\nRelatório salvo em: {BUDGET_ALERTS_PATH}")

    return report


if __name__ == "__main__":
    run_budget_alerts_step()