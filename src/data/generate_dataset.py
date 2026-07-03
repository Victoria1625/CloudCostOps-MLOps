from __future__ import annotations

import calendar
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import RAW_DATA_PATH, RANDOM_STATE
from src.utils.io import save_csv


@dataclass(frozen=True)
class ServiceConfig:
    resource_type: str
    base_unit_price: float
    base_usage: float
    savings_eligible: bool
    waste_sensitive: bool


SERVICES = {
    "EC2": ServiceConfig("compute", 0.12, 900, True, True),
    "S3": ServiceConfig("storage", 0.023, 7000, False, False),
    "Lambda": ServiceConfig("serverless", 0.000016, 1_800_000, False, False),
    "RDS": ServiceConfig("database", 0.22, 520, True, True),
    "Athena": ServiceConfig("analytics", 5.00, 20, False, False),
    "Glue": ServiceConfig("etl", 0.44, 380, False, False),
    "CloudWatch": ServiceConfig("observability", 0.03, 1300, False, False),
    "EKS": ServiceConfig("containers", 0.10, 850, True, True),
    "Redshift": ServiceConfig("warehouse", 0.35, 480, True, True),
    "NAT Gateway": ServiceConfig("network", 0.045, 2500, False, False),
    "Data Transfer": ServiceConfig("network", 0.09, 1800, False, False),
    "SageMaker": ServiceConfig("ml", 0.72, 180, True, True),
}


TEAMS = {
    "Data Platform": {
        "projects": ["Analytics Core", "Data Lake", "ML Platform"],
        "cost_center": "CC-DATA",
        "business_unit": "Technology",
        "monthly_budget": 95000,
        "owner": "data-platform-finops",
    },
    "Digital Channels": {
        "projects": ["Mobile App", "Internet Banking", "Customer Portal"],
        "cost_center": "CC-DIGITAL",
        "business_unit": "Retail Banking",
        "monthly_budget": 82000,
        "owner": "digital-channels-finops",
    },
    "Risk Analytics": {
        "projects": ["Fraud Detection", "Credit Risk", "Risk Monitoring"],
        "cost_center": "CC-RISK",
        "business_unit": "Risk",
        "monthly_budget": 76000,
        "owner": "risk-analytics-finops",
    },
    "Operations": {
        "projects": ["Backoffice Automation", "Workflow Engine", "Cost Governance"],
        "cost_center": "CC-OPS",
        "business_unit": "Operations",
        "monthly_budget": 58000,
        "owner": "operations-finops",
    },
}


ENVIRONMENTS = {
    "dev": 0.45,
    "staging": 0.72,
    "prod": 1.38,
}


REGIONS = {
    "us-east-1": 1.00,
    "us-west-2": 1.08,
    "sa-east-1": 1.20,
}


PROJECT_SERVICE_AFFINITY = {
    "Analytics Core": ["Athena", "Glue", "Redshift", "S3", "CloudWatch"],
    "Data Lake": ["S3", "Glue", "Athena", "Data Transfer", "CloudWatch"],
    "ML Platform": ["SageMaker", "EC2", "S3", "EKS", "CloudWatch"],
    "Mobile App": ["Lambda", "EC2", "EKS", "NAT Gateway", "Data Transfer", "CloudWatch"],
    "Internet Banking": ["EC2", "RDS", "EKS", "CloudWatch", "NAT Gateway"],
    "Customer Portal": ["Lambda", "RDS", "CloudWatch", "Data Transfer", "S3"],
    "Fraud Detection": ["SageMaker", "Athena", "Glue", "Redshift", "S3"],
    "Credit Risk": ["SageMaker", "Redshift", "RDS", "Athena", "S3"],
    "Risk Monitoring": ["CloudWatch", "Athena", "Glue", "EKS", "S3"],
    "Backoffice Automation": ["Lambda", "RDS", "EC2", "CloudWatch", "S3"],
    "Workflow Engine": ["EKS", "EC2", "RDS", "CloudWatch", "NAT Gateway"],
    "Cost Governance": ["Athena", "Glue", "S3", "CloudWatch", "Data Transfer"],
}


ANOMALY_TYPES = [
    "unexpected_compute_scale_up",
    "data_pipeline_backfill",
    "storage_retention_policy_missed",
    "network_egress_spike",
    "observability_log_volume_spike",
    "ml_training_experiment_spike",
    "unoptimized_database_instance",
]


def get_days_in_month(date: pd.Timestamp) -> int:
    return calendar.monthrange(date.year, date.month)[1]


def calculate_calendar_factor(date: pd.Timestamp) -> float:
    """
    Simula sazonalidade mensal e semanal.
    """

    monthly_factor = {
        1: 0.90,
        2: 0.94,
        3: 1.00,
        4: 1.04,
        5: 1.07,
        6: 1.10,
        7: 1.12,
        8: 1.08,
        9: 1.06,
        10: 1.12,
        11: 1.22,
        12: 1.30,
    }[date.month]

    weekday_factor = 0.78 if date.dayofweek >= 5 else 1.06

    return monthly_factor * weekday_factor


def calculate_operational_event_factor(
    date: pd.Timestamp,
    team: str,
    project: str,
    service: str,
) -> tuple[float, list[str]]:
    """
    Cria eventos operacionais explicáveis que afetam custo.
    """

    factor = 1.0
    events = []

    is_month_end = date.day >= get_days_in_month(date) - 2
    is_monday = date.dayofweek == 0
    is_sunday = date.dayofweek == 6

    if is_month_end and service in ["Athena", "Glue", "Redshift", "RDS"]:
        factor *= 1.35
        events.append("month_end_processing")

    if is_monday and service in ["CloudWatch", "EKS", "EC2", "Lambda"]:
        factor *= 1.12
        events.append("weekly_deployment_window")

    if is_sunday and service in ["S3", "RDS", "Data Transfer"]:
        factor *= 1.18
        events.append("scheduled_backup")

    if team == "Digital Channels" and date.month in [11, 12] and service in [
        "Lambda",
        "EC2",
        "EKS",
        "Data Transfer",
        "CloudWatch",
    ]:
        factor *= 1.28
        events.append("seasonal_digital_campaign")

    if project in ["Fraud Detection", "Credit Risk"] and service in [
        "SageMaker",
        "Athena",
        "Glue",
        "Redshift",
    ]:
        if date.dayofweek in [1, 3]:
            factor *= 1.22
            events.append("risk_model_batch_processing")

    if project == "Cost Governance" and service in ["Athena", "Glue", "S3"]:
        factor *= 1.15
        events.append("finops_reporting_workload")

    return factor, events


def calculate_commitment_discount(
    service_config: ServiceConfig,
    environment: str,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """
    Simula cobertura de Savings Plans/Reserved Instances.
    """

    if not service_config.savings_eligible:
        return 0.0, 0.0

    if environment == "prod":
        commitment_coverage = rng.uniform(0.35, 0.78)
    elif environment == "staging":
        commitment_coverage = rng.uniform(0.10, 0.35)
    else:
        commitment_coverage = rng.uniform(0.00, 0.18)

    discount_rate = commitment_coverage * rng.uniform(0.12, 0.32)

    return round(float(commitment_coverage), 4), round(float(discount_rate), 4)


def calculate_waste_indicators(
    service_config: ServiceConfig,
    environment: str,
    rng: np.random.Generator,
) -> tuple[float, float, str]:
    """
    Simula desperdício operacional: recurso ocioso, oportunidade de rightsizing
    e nível de risco FinOps.
    """

    if not service_config.waste_sensitive:
        return 0.0, 1.0, "low"

    if environment == "prod":
        idle_resource_pct = rng.beta(2, 8)
    elif environment == "staging":
        idle_resource_pct = rng.beta(3, 6)
    else:
        idle_resource_pct = rng.beta(4, 5)

    rightsizing_score = max(0.0, 1.0 - idle_resource_pct + rng.normal(0, 0.05))
    rightsizing_score = min(rightsizing_score, 1.0)

    if idle_resource_pct >= 0.45:
        waste_risk = "high"
    elif idle_resource_pct >= 0.25:
        waste_risk = "medium"
    else:
        waste_risk = "low"

    return (
        round(float(idle_resource_pct), 4),
        round(float(rightsizing_score), 4),
        waste_risk,
    )


def choose_services_for_project(
    project: str,
    rng: np.random.Generator,
) -> list[str]:
    """
    Escolhe serviços com preferência pelos serviços mais coerentes para o projeto,
    mas mantém variação para parecer ambiente real.
    """

    core_services = PROJECT_SERVICE_AFFINITY[project]
    other_services = [service for service in SERVICES if service not in core_services]

    number_of_core_services = rng.integers(3, min(len(core_services), 5) + 1)
    number_of_extra_services = rng.integers(1, 4)

    selected_core = rng.choice(
        core_services,
        size=number_of_core_services,
        replace=False,
    )

    selected_extra = rng.choice(
        other_services,
        size=number_of_extra_services,
        replace=False,
    )

    return list(selected_core) + list(selected_extra)


def generate_usage_components(
    service_config: ServiceConfig,
    usage_quantity: float,
    environment: str,
    rng: np.random.Generator,
) -> dict:
    """
    Cria componentes de uso diferentes por tipo de recurso.
    """

    data_processed_gb = 0.0
    compute_hours = 0.0
    storage_gb = 0.0
    network_gb = 0.0
    request_count_million = 0.0
    gpu_hours = 0.0

    resource_type = service_config.resource_type

    if resource_type in ["analytics", "etl", "warehouse", "ml"]:
        data_processed_gb = usage_quantity * rng.uniform(0.8, 2.2)

    if resource_type in ["compute", "containers", "database", "warehouse"]:
        compute_hours = usage_quantity * rng.uniform(0.55, 1.45)

    if resource_type == "storage":
        storage_gb = usage_quantity * rng.uniform(0.9, 1.35)

    if resource_type == "network":
        network_gb = usage_quantity * rng.uniform(0.75, 1.55)

    if resource_type == "serverless":
        request_count_million = usage_quantity / 1_000_000

    if resource_type == "ml":
        gpu_hours = usage_quantity * rng.uniform(0.15, 0.55)

    if environment == "prod":
        production_multiplier = rng.uniform(1.05, 1.35)
        data_processed_gb *= production_multiplier
        compute_hours *= production_multiplier
        network_gb *= production_multiplier
        request_count_million *= production_multiplier

    return {
        "data_processed_gb": round(float(data_processed_gb), 2),
        "compute_hours": round(float(compute_hours), 2),
        "storage_gb": round(float(storage_gb), 2),
        "network_gb": round(float(network_gb), 2),
        "request_count_million": round(float(request_count_million), 4),
        "gpu_hours": round(float(gpu_hours), 2),
    }


def apply_anomaly_if_needed(
    daily_cost: float,
    usage_quantity: float,
    service: str,
    service_config: ServiceConfig,
    rng: np.random.Generator,
) -> tuple[float, float, int, str]:
    """
    Aplica anomalias com causa-raiz sintética.
    """

    anomaly_probability = 0.026

    if service in ["NAT Gateway", "Data Transfer", "CloudWatch", "SageMaker"]:
        anomaly_probability += 0.018

    if rng.random() >= anomaly_probability:
        return daily_cost, usage_quantity, 0, "none"

    anomaly_type = rng.choice(ANOMALY_TYPES)

    if anomaly_type == "unexpected_compute_scale_up" and service_config.resource_type in [
        "compute",
        "containers",
        "database",
    ]:
        spike_factor = rng.uniform(1.6, 3.2)
    elif anomaly_type == "data_pipeline_backfill" and service in [
        "Athena",
        "Glue",
        "Redshift",
        "S3",
    ]:
        spike_factor = rng.uniform(1.8, 3.8)
    elif anomaly_type == "storage_retention_policy_missed" and service == "S3":
        spike_factor = rng.uniform(1.5, 2.7)
    elif anomaly_type == "network_egress_spike" and service in [
        "NAT Gateway",
        "Data Transfer",
    ]:
        spike_factor = rng.uniform(2.0, 4.5)
    elif anomaly_type == "observability_log_volume_spike" and service == "CloudWatch":
        spike_factor = rng.uniform(1.7, 3.5)
    elif anomaly_type == "ml_training_experiment_spike" and service == "SageMaker":
        spike_factor = rng.uniform(2.0, 5.0)
    elif anomaly_type == "unoptimized_database_instance" and service == "RDS":
        spike_factor = rng.uniform(1.5, 2.8)
    else:
        spike_factor = rng.uniform(1.3, 2.1)

    daily_cost *= spike_factor
    usage_quantity *= spike_factor

    return daily_cost, usage_quantity, 1, str(anomaly_type)


def generate_daily_record(
    date: pd.Timestamp,
    service: str,
    team: str,
    project: str,
    environment: str,
    region: str,
    rng: np.random.Generator,
) -> dict:
    """
    Gera uma linha diária de custo cloud com contexto FinOps.
    """

    service_config = SERVICES[service]
    team_config = TEAMS[team]

    calendar_factor = calculate_calendar_factor(date)
    event_factor, events = calculate_operational_event_factor(
        date=date,
        team=team,
        project=project,
        service=service,
    )

    environment_factor = ENVIRONMENTS[environment]
    region_factor = REGIONS[region]

    trend_factor = 1 + ((date - pd.Timestamp("2025-01-01")).days / 365) * 0.14

    usage_noise = max(rng.normal(loc=1.0, scale=0.14), 0.25)

    usage_quantity = (
        service_config.base_usage
        * calendar_factor
        * event_factor
        * environment_factor
        * region_factor
        * trend_factor
        * usage_noise
    )

    commitment_coverage, discount_rate = calculate_commitment_discount(
        service_config=service_config,
        environment=environment,
        rng=rng,
    )

    idle_resource_pct, rightsizing_score, waste_risk = calculate_waste_indicators(
        service_config=service_config,
        environment=environment,
        rng=rng,
    )

    unit_price = service_config.base_unit_price * region_factor

    gross_cost = usage_quantity * unit_price

    effective_cost = gross_cost * (1 - discount_rate)

    if service_config.waste_sensitive:
        effective_cost *= 1 + (idle_resource_pct * 0.28)

    effective_cost, usage_quantity, anomaly_flag, anomaly_type = apply_anomaly_if_needed(
        daily_cost=effective_cost,
        usage_quantity=usage_quantity,
        service=service,
        service_config=service_config,
        rng=rng,
    )

    usage_components = generate_usage_components(
        service_config=service_config,
        usage_quantity=usage_quantity,
        environment=environment,
        rng=rng,
    )

    deployment_count = rng.poisson(lam=4 if environment == "prod" else 1)
    autoscaling_events = rng.poisson(
        lam=3 if service_config.resource_type in ["compute", "containers", "serverless"] else 0.5
    )

    if "weekly_deployment_window" in events:
        deployment_count += rng.integers(2, 8)
        autoscaling_events += rng.integers(1, 5)

    active_users = (
        rng.integers(3500, 55000)
        if environment == "prod"
        else rng.integers(100, 6000)
    )

    project_count = len(team_config["projects"])
    estimated_active_services_per_project = 6

    daily_budget_allocated = (
        team_config["monthly_budget"]
        / get_days_in_month(date)
        / project_count
        / estimated_active_services_per_project
    )

    if environment == "prod":
        daily_budget_allocated *= 1.25
    elif environment == "dev":
        daily_budget_allocated *= 0.70

    budget_consumption_ratio = effective_cost / daily_budget_allocated

    if budget_consumption_ratio >= 1.70:
        budget_risk = "high"
    elif budget_consumption_ratio >= 1.00:
        budget_risk = "medium"
    else:
        budget_risk = "low"

    carbon_estimate_kg = effective_cost * rng.uniform(0.18, 0.42)

    event_list = "|".join(events) if events else "none"

    return {
        "date": date.strftime("%Y-%m-%d"),
        "year": date.year,
        "month": date.month,
        "day": date.day,
        "day_of_week": date.dayofweek,
        "week_of_year": int(date.isocalendar().week),
        "is_weekend": int(date.dayofweek >= 5),
        "service": service,
        "resource_type": service_config.resource_type,
        "team": team,
        "project": project,
        "environment": environment,
        "region": region,
        "cost_center": team_config["cost_center"],
        "business_unit": team_config["business_unit"],
        "owner": team_config["owner"],
        "usage_quantity": round(float(usage_quantity), 2),
        "unit_price": round(float(unit_price), 6),
        "gross_cost": round(float(gross_cost), 2),
        "discount_rate": round(float(discount_rate), 4),
        "commitment_coverage": round(float(commitment_coverage), 4),
        "daily_cost": round(float(effective_cost), 2),
        "monthly_budget": float(team_config["monthly_budget"]),
        "daily_budget_allocated": round(float(daily_budget_allocated), 2),
        "budget_consumption_ratio": round(float(budget_consumption_ratio), 4),
        "budget_risk": budget_risk,
        "deployment_count": int(deployment_count),
        "autoscaling_events": int(autoscaling_events),
        "active_users": int(active_users),
        "data_processed_gb": usage_components["data_processed_gb"],
        "compute_hours": usage_components["compute_hours"],
        "storage_gb": usage_components["storage_gb"],
        "network_gb": usage_components["network_gb"],
        "request_count_million": usage_components["request_count_million"],
        "gpu_hours": usage_components["gpu_hours"],
        "idle_resource_pct": idle_resource_pct,
        "rightsizing_score": rightsizing_score,
        "waste_risk": waste_risk,
        "carbon_estimate_kg": round(float(carbon_estimate_kg), 2),
        "operational_event": event_list,
        "cost_anomaly_flag": int(anomaly_flag),
        "anomaly_type": anomaly_type,
    }


def generate_cloud_cost_dataset(
    start_date: str = "2025-01-01",
    end_date: str = "2026-06-30",
) -> pd.DataFrame:
    """
    Gera um dataset sintético de custos cloud com características FinOps.

    Cada linha representa o custo diário de um serviço cloud
    por time, projeto, ambiente e região.
    """

    rng = np.random.default_rng(RANDOM_STATE)

    dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D",
    )

    records = []

    for date in dates:
        for team, team_config in TEAMS.items():
            for project in team_config["projects"]:
                selected_services = choose_services_for_project(project, rng)

                for service in selected_services:
                    environment = rng.choice(
                        list(ENVIRONMENTS.keys()),
                        p=[0.28, 0.20, 0.52],
                    )

                    region = rng.choice(
                        list(REGIONS.keys()),
                        p=[0.55, 0.15, 0.30],
                    )

                    record = generate_daily_record(
                        date=date,
                        service=service,
                        team=team,
                        project=project,
                        environment=environment,
                        region=region,
                        rng=rng,
                    )

                    records.append(record)

    df = pd.DataFrame(records)

    df = df.sort_values(
        by=[
            "date",
            "team",
            "project",
            "service",
            "environment",
            "region",
        ],
    ).reset_index(drop=True)

    return df


def print_dataset_summary(df: pd.DataFrame) -> None:
    """
    Mostra um resumo útil para validar a qualidade do dataset.
    """

    print("Resumo do dataset:")
    print(f"Linhas: {df.shape[0]}")
    print(f"Colunas: {df.shape[1]}")
    print(f"Período: {df['date'].min()} até {df['date'].max()}")
    print(f"Custo total simulado: {df['daily_cost'].sum():,.2f}")
    print(f"Custo médio diário por linha: {df['daily_cost'].mean():,.2f}")
    print(f"Anomalias simuladas: {df['cost_anomaly_flag'].sum()}")
    print("\nTop 5 serviços por custo:")
    print(df.groupby("service")["daily_cost"].sum().sort_values(ascending=False).head(5))
    print("\nDistribuição de budget risk:")
    print(df["budget_risk"].value_counts())


def run_dataset_generation() -> pd.DataFrame:
    """
    Executa a geração da base e salva em data/raw/cloud_costs.csv.
    """

    print("Iniciando geração do dataset sintético de custos cloud...")

    df = generate_cloud_cost_dataset()

    save_csv(df, RAW_DATA_PATH)

    print("Dataset gerado com sucesso.")
    print(f"Arquivo salvo em: {RAW_DATA_PATH}")

    print_dataset_summary(df)

    return df


if __name__ == "__main__":
    run_dataset_generation()