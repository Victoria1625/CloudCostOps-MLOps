# CloudCostOps MLOps

CloudCostOps é um projeto de MLOps aplicado a FinOps para previsão de custos em cloud, detecção de anomalias, alertas de orçamento, monitoramento de drift e decisão automatizada de retreinamento.

O objetivo do projeto é simular um fluxo completo de Machine Learning em produção: desde a geração e validação dos dados até o treinamento, previsão, monitoramento, alertas, registro de metadados, tracking com MLflow e testes automatizados.

---

## Visão geral

Este projeto foi desenvolvido para demonstrar uma arquitetura prática de MLOps aplicada ao contexto de custos em cloud.

O sistema prevê o custo diário de recursos em cloud e monitora a qualidade das previsões em um cenário de produção simulada. Além disso, identifica anomalias de custo, riscos de orçamento, drift nos dados e decide se o modelo deve ou não ser retreinado.

A lógica principal do projeto é:

```text
Dados FinOps sintéticos
→ Validação de dados
→ Feature engineering temporal
→ Split temporal
→ Treinamento do modelo
→ Avaliação e backtesting
→ Batch forecast
→ Monitoramento de produção
→ Anomalias, orçamento e drift
→ Alert rules
→ Decisão de retreinamento
→ Model metadata
→ MLflow tracking
→ Testes automatizados
```

---

## Problema abordado

Em ambientes cloud, custos podem variar por diversos fatores:

- aumento de uso de serviços;
- mudanças em workloads;
- picos operacionais;
- backfills de dados;
- experimentos de Machine Learning;
- uso ineficiente de recursos;
- mudanças na distribuição dos dados;
- estouro de orçamento por time, projeto ou serviço.

O projeto simula esse cenário e propõe uma solução que responde perguntas como:

- Qual será o custo diário previsto?
- O modelo está performando bem?
- Existem anomalias relevantes de custo?
- Algum serviço, time ou projeto está em risco de orçamento?
- Os dados de produção mudaram em relação ao treino?
- O modelo deve ser retreinado?
- Quais ações devem ser tomadas?

---

## Principais entregas

- Dataset sintético realista de custos cloud/FinOps.
- Validação automatizada de qualidade dos dados.
- Feature engineering temporal com lags, rolling windows e crescimento de custo.
- Split temporal entre treino, teste e produção simulada.
- Modelo XGBoost para previsão de custo diário.
- Avaliação com MAE, RMSE, MAPE, WAPE, SMAPE e R².
- Backtesting mensal com janela temporal.
- Batch forecast para produção simulada.
- Monitoramento de performance em produção.
- Detecção de anomalias de custo.
- Alertas de orçamento.
- Detecção de data drift.
- Pipeline de simulação de drift.
- Pipeline de teste de anomalias.
- Regras consolidadas de alerta.
- Decisão automatizada de retreinamento.
- Registro de metadados do modelo.
- Tracking de experimento com MLflow.
- Testes automatizados com pytest.
- CI com GitHub Actions.

---

## Arquitetura do projeto

```text
CloudCostOps-MLOps/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── production/
│   └── predictions/
├── models/
├── reports/
│   ├── model_metrics/
│   ├── drift_reports/
│   ├── anomaly_reports/
│   └── monitoring/
├── src/
│   ├── data/
│   ├── features/
│   ├── training/
│   ├── inference/
│   ├── monitoring/
│   ├── registry/
│   ├── tracking/
│   └── utils/
├── pipelines/
├── tests/
├── .github/workflows/
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Stack utilizada

- Python
- pandas
- numpy
- scikit-learn
- XGBoost
- MLflow
- pytest
- joblib
- GitHub Actions

---

## Dataset

O dataset é sintético e simula dados de custos cloud em um contexto FinOps.

Ele inclui informações como:

- data;
- serviço cloud;
- tipo de recurso;
- time;
- projeto;
- ambiente;
- região;
- centro de custo;
- unidade de negócio;
- uso;
- preço unitário;
- custo bruto;
- desconto;
- cobertura de compromisso;
- custo diário;
- orçamento mensal;
- risco de orçamento;
- eventos operacionais;
- risco de desperdício;
- estimativa de carbono;
- flag de anomalia.

Exemplos de serviços simulados:

- EC2;
- S3;
- Lambda;
- RDS;
- Athena;
- Glue;
- CloudWatch;
- EKS;
- Redshift;
- NAT Gateway;
- Data Transfer;
- SageMaker.

---

## Modelo

O modelo utilizado é um `XGBoostRegressor` encapsulado em um pipeline do scikit-learn.

O pipeline inclui:

- tratamento de valores ausentes;
- padronização de variáveis numéricas;
- one-hot encoding de variáveis categóricas;
- modelo de regressão com XGBoost.

Target:

```text
daily_cost
```

Features numéricas incluem:

```text
year
month
day
day_of_week
week_of_year
is_weekend
monthly_budget
daily_budget_allocated
budget_available_ratio
lag_1_cost
lag_7_cost
lag_14_cost
rolling_mean_7
rolling_mean_14
rolling_std_7
cost_growth_1d
cost_growth_7d
```

Features categóricas incluem:

```text
service
resource_type
team
project
environment
region
cost_center
business_unit
owner
operational_event
```

---

## Métricas do modelo

Avaliação temporal em conjunto de teste:

```text
MAE: 23.90
RMSE: 42.52
MAPE: 14.18%
WAPE: 14.50%
SMAPE: 14.33%
R²: 0.8632
```

Monitoramento em produção simulada:

```text
WAPE: 15.24%
MAPE: 14.40%
R²: 0.8145
Bias: underestimated
Diferença total de custo: -27,043.18
```

Interpretação:

O modelo apresenta boa performance geral, mas tende a subestimar custos em produção simulada, o que é relevante para o contexto FinOps.

---

## Monitoramento

O projeto possui uma camada de monitoramento composta por quatro frentes principais.

### 1. Forecast performance

Avalia a qualidade da previsão em produção simulada.

Métricas utilizadas:

- MAE;
- RMSE;
- MAPE;
- WAPE;
- SMAPE;
- R²;
- diferença total entre custo real e previsto;
- viés do modelo.

Resultado observado:

```text
WAPE: 15.24%
Status: warning
Cost bias: underestimated
```

---

### 2. Anomaly detection

Detecta casos em que o custo real ficou muito acima do custo previsto.

Resultado observado:

```text
Total de linhas: 2153
Anomalias detectadas: 201
Taxa de anomalia: 9.33%
Anomalias críticas: 48
Impacto financeiro acima do previsto: 19,655.13
Maior cost_ratio: 4.84
```

Principais serviços com anomalias:

```text
CloudWatch
EKS
RDS
Athena
SageMaker
```

---

### 3. Budget alerts

Classifica riscos de orçamento com base no custo previsto.

Resultado observado:

```text
Status geral: critical
Low risk: 1096
Medium risk: 722
High risk: 335
High risk rate: 15.56%
Custo previsto total: 359,422.76
```

Principais serviços por custo previsto:

```text
S3
Glue
Data Transfer
Redshift
RDS
```

---

### 4. Data drift detection

Compara a distribuição dos dados de produção com os dados de treino.

No cenário normal:

```text
Drift detectado: false
Features avaliadas: 27
Features com drift: 0
```

No cenário de drift simulado:

```text
Drift detectado: true
Features avaliadas: 27
Features com drift: 13
```

Features com drift detectadas no cenário simulado:

```text
lag_1_cost
lag_7_cost
lag_14_cost
rolling_mean_7
rolling_mean_14
rolling_std_7
cost_growth_1d
cost_growth_7d
service
resource_type
environment
region
operational_event
```

---

## Alert rules

O projeto consolida os sinais de monitoramento em um resumo final.

Exemplo de saída:

```json
{
  "overall_status": "critical",
  "retraining_recommended": false,
  "main_reason": "Budget risk is critical, but no data drift was detected.",
  "status_by_area": {
    "forecast_performance": "warning",
    "anomaly_detection": "warning",
    "budget_alerts": "critical",
    "data_drift": "healthy"
  }
}
```

Interpretação:

O sistema está crítico por risco financeiro/orçamentário, mas não há evidência de drift ou degradação extrema que justifique retreinamento imediato.

---

## Decisão de retreinamento

O arquivo `retraining_trigger.py` transforma o resumo de monitoramento em uma decisão formal de retreinamento.

Exemplo de saída:

```json
{
  "retraining_required": false,
  "decision_reason": "No immediate retraining required because data drift was not detected and forecast performance is not critical.",
  "overall_status": "critical",
  "triggered_by": [],
  "blocked_by": [
    "data_drift is healthy",
    "forecast_performance is not critical",
    "anomaly_detection is not critical"
  ],
  "recommended_next_step": "Investigate budget risk and cost anomalies before retraining."
}
```

A principal regra de negócio é:

```text
Status crítico não significa retreinamento automático.
```

No cenário observado, o problema principal é operacional/financeiro, não necessariamente degradação do modelo.

---

## MLflow Tracking

O projeto utiliza MLflow para registrar:

- parâmetros do modelo;
- métricas;
- artefatos;
- relatórios;
- metadados;
- modelo treinado.

Para abrir a interface do MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Depois acesse:

```text
http://127.0.0.1:5000
```

Experimento:

```text
CloudCostOps - Cloud Cost Forecasting
```

Run:

```text
xgboost_cloud_cost_forecasting
```

---

## Pipelines

O projeto possui pipelines para executar as etapas principais.

### Pipeline de dados

```bash
python -m pipelines.data_pipeline
```

Executa:

```text
generate_dataset
validate_data
build_features
split_data
```

---

### Pipeline de treinamento

```bash
python -m pipelines.training_pipeline
```

Executa:

```text
train_model
evaluate_model
backtesting
```

---

### Pipeline de previsão

```bash
python -m pipelines.forecasting_pipeline
```

Executa:

```text
batch_forecast
```

---

### Pipeline de monitoramento

```bash
python -m pipelines.monitoring_pipeline
```

Executa:

```text
forecast_performance
detect_anomalies
budget_alerts
detect_drift
alert_rules
retraining_trigger
model_metadata
mlflow_tracking
```

---

### Pipeline de teste de drift

```bash
python -m pipelines.drift_test_pipeline
```

Executa:

```text
simulate_drift
detect_drift
```

Esse pipeline simula uma mudança artificial nos dados de produção e valida se o detector identifica drift.

---

### Pipeline de teste de anomalias

```bash
python -m pipelines.anomaly_test_pipeline
```

Executa:

```text
detect_anomalies
budget_alerts
alert_rules
retraining_trigger
```



---

## Testes automatizados

O projeto possui testes com pytest para validar regras essenciais.

Cobertura atual:

```text
test_data_validation.py
test_feature_engineering.py
test_anomaly_detection.py
test_budget_alerts.py
test_drift_detection.py
test_retraining_trigger.py
```

Total atual:

```text
35 testes passando
```

Os testes validam:

- qualidade dos dados;
- colunas obrigatórias;
- valores nulos;
- duplicidades;
- datas inválidas;
- valores negativos;
- criação de features temporais;
- cálculo de anomalias;
- regras de alerta de orçamento;
- detecção de drift;
- decisão de retreinamento.

---

## CI com GitHub Actions

O projeto possui workflow de testes automatizados em:

```text
.github/workflows/tests.yml
```

O workflow executa:

```text
checkout
setup python
install dependencies
pytest
```

---

## Principais decisões técnicas

### Split temporal

O projeto utiliza split temporal para simular um cenário mais realista de previsão.

```text
Treino: histórico passado
Teste: meses posteriores
Produção: mês mais recente
```

---

### Prevenção de leakage

As features temporais foram construídas usando apenas informações passadas.

Exemplo:

```text
lag_1_cost
lag_7_cost
rolling_mean_7 com shift
cost_growth usando custos anteriores
```

O objetivo é evitar que o modelo tenha acesso ao valor atual do target durante o treino.

---

### WAPE como métrica principal

O WAPE foi usado como uma das métricas principais porque é adequado para avaliação de erro agregado em custos.

```text
WAPE = soma dos erros absolutos / soma dos valores reais
```

---

### Retreinamento não automático

O projeto diferencia:

```text
alerta operacional
```

de:

```text
necessidade de retreinamento
```

Um orçamento crítico pode exigir investigação FinOps, mas não necessariamente retreinamento do modelo.

---

## Resultados principais

| Área | Resultado |
|---|---|
| Modelo | XGBoostRegressor |
| Target | daily_cost |
| WAPE teste | 14.50% |
| WAPE produção | 15.24% |
| R² teste | 0.8632 |
| R² produção | 0.8145 |
| Anomalias detectadas | 201 |
| Anomalias críticas | 48 |
| Budget status | critical |
| Drift normal | false |
| Drift simulado | true |
| Retreinamento recomendado | false |
| Testes | 35 passed |

---

## O que este projeto demonstra

Este projeto demonstra conhecimentos em:

- Machine Learning aplicado;
- MLOps;
- FinOps;
- feature engineering temporal;
- validação de dados;
- split temporal;
- model training;
- model evaluation;
- backtesting;
- batch inference;
- model monitoring;
- anomaly detection;
- budget alerts;
- drift detection;
- retraining decision;
- model registry simples;
- MLflow tracking;
- testes automatizados;
- CI com GitHub Actions;
- organização de projeto Python para portfólio.

---

## Próximas melhorias possíveis

- Adicionar dashboard com Streamlit ou FastAPI.
- Criar API de inferência online.
- Adicionar Evidently AI para relatórios de drift.
- Adicionar Docker.
- Criar Makefile para simplificar comandos.
- Registrar múltiplas versões do modelo.
- Comparar modelos diferentes no MLflow.
- Adicionar cobertura de testes.
- Criar deploy simulado.

---