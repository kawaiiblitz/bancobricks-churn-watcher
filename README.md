<p align="center">
  <img src="assets/bancobricks_logo.png" alt="BancoBricks" width="180">
</p>

# agents_workshop_banking_churn — Taller de agentes "Churn Watcher" (BancoBricks)

Desarrollo agéntico de punta a punta en Databricks en 2 horas, sobre un caso de **churn bancario**.
*BancoBricks es un banco ficticio: todos los datos, nombres y eventos son sintéticos.*

**El agente:** *Churn Watcher*. Todos los días revisa los KPIs de retención (cierres de cuenta, cancelaciones de tarjeta,
quejas, transferencias salientes), detecta picos inesperados, descompone el cambio por segmento para encontrar la causa probable,
lo cruza con el calendario de negocio, dimensiona a los clientes en riesgo con un modelo de ML de churn, recomienda la oferta de
retención del playbook y propone una alerta para Slack que **una persona aprueba** antes de publicarse.

## Agenda (120 min, instructor-led, en español)

| # | Min | Bloque | Notebook |
|---|---|---|---|
| — | — | Portada, objetivos, arquitectura | `notebooks/00_AGENDA.py` |
| 1 | 12 | Intro y construir-o-configurar: qué es un agente, el caso Churn Watcher, Genie Agents vs un agente propio con LangGraph | `notebooks/01_Lecture_Intro_Construir_o_Configurar.py` |
| 2 | 25 | Agente propio con LangGraph: prompt, estado, el ciclo de llamadas a herramientas, `ResponsesAgent`, `agentbricks dev` | `notebooks/02_Demo_Agente_LangGraph.py` |
| 3 | 22 | Herramientas: funciones de UC, modelo de churn como herramienta, Vector Search, Genie, MCP administrado | `notebooks/03_Demo_Herramientas.py` |
| 4 | 10 | Seguridad, acceso y HITL: SP vs OBO, secretos, mínimo privilegio, PII y column masks, cola de aprobación, memoria | `notebooks/04_Demo_Seguridad_Acceso_HITL.py` |
| 5 | 10 | Trazas y depuración con MLflow | `notebooks/05_Demo_Trazas_Depuracion.py` |
| 6 | 23 | Evaluación: ground truth, jueces, scorers deterministas, comparación de prompts v1 vs v2 | `notebooks/06_Demo_Evaluacion.py` |
| 7 | 18 | Despliegue, Slack y producción: `agents.deploy()`, Review App, AI Gateway, costo, Asset Bundles, shadow → gated → auto, monitoreo | `notebooks/07_Demo_Despliegue_Slack_Produccion.py` |

Material del instructor: `docs/Guia_Instructor_BancoBricks.md` (+ PDF).

## Los archivos `agent.py` (el corazón del taller)

El mismo núcleo (`churn_watcher_core`: grafo LangGraph, prompts y herramientas) se expone con dos `agent.py`, uno por camino de despliegue:

| Archivo | Camino | Qué hace |
|---|---|---|
| [`src/agent.py`](src/agent.py) | **B** · Model Serving | `ResponsesAgent` de MLflow con *models-from-code*: MLflow registra este archivo y `agents.deploy()` lo publica como endpoint (`churn-watcher`), con Review App, AI Gateway y el job diario del bundle. Memoria opcional en Lakebase y `rollout_mode` (shadow, gated, auto) controlado por el operador. |
| [`churn_watcher_agentbricks/agent/agent.py`](churn_watcher_agentbricks/agent/agent.py) | **A** · Agent Bricks App | Agente del proyecto Agent Bricks CLI que corre dentro de la Databricks App `agent-bricks-churn-watcher`: sesiones y memoria en Lakebase, herramientas vía MCP administrado y Genie, aprobación humana (HITL) antes de proponer la alerta a Slack. |

## Arquitectura: un núcleo, dos caminos de despliegue

```
                          ┌──────────── src/churn_watcher_core ────────────┐
Unity Catalog             │ LangGraph StateGraph · prompt v1/v2 · tools     │
 bb_gold (Metric Views)   │ detect → decompose → explain → classify →       │
 UC functions  ◄──────────┤ size at-risk customers → propose_retention_alert│
 churn model scores       └───────────────┬────────────────────┬───────────┘
 Genie · Vector Search                    │                    │
 alert_drafts (cola)        Path B: src/agent.py        Path A: churn_watcher_agentbricks/
 UC HTTP conn → Slack       ResponsesAgent →            Agent Bricks CLI → Databricks App
                            agents.deploy()             Lakebase sessions + memoria,
                            Review App · AI Gateway     herramientas vía MCP administrado
                            job diario (DAB)
```

## Mapa del repositorio

| Ruta | Qué es |
|---|---|
| `notebooks/` | Notebooks del taller (estilo Academy, en español) + `00_Setup_Instructor.py` + `Includes/` |
| `notebooks/Includes/sql/01_data.sql` | Datos sintéticos de retención con 5 anomalías inyectadas (ground truth) + panel de 50k clientes |
| `notebooks/Includes/churn_model.py` | Modelo de churn (scikit-learn) → UC `bb_ml.churn_model@champion` → `bb_gold.customer_churn_scores` |
| `notebooks/Includes/sql/02_tools.sql` | Funciones UC `detect_churn_anomalies`, `decompose_churn_change`, `get_business_context`, `get_at_risk_customers` |
| `notebooks/Includes/sql/03_semantic_and_state.sql` | Metric Views, documentos de conocimiento (Vector Search), cola `alert_drafts` |
| `notebooks/Includes/sql/04_agent_grants.sql` | Grants de mínimo privilegio para las identidades del agente |
| `notebooks/Includes/sql/05_workshop_access.sql` | Acceso completo para co-instructores |
| `src/churn_watcher_core/` | Núcleo compartido: `graph.py`, `prompts.py`, `tools.py`, `config.py`, `publisher.py` |
| `src/agent.py` | `ResponsesAgent` (models-from-code) para Model Serving |
| `src/jobs/` | Tareas del job diario: `detect_and_propose.py`, `publish_slack.py` |
| `churn_watcher_agentbricks/` | Proyecto Agent Bricks CLI (LangGraph) conectado al núcleo compartido |
| `resources/`, `databricks.yml` | Asset Bundle: `workshop_setup`, `workshop_build` (verificación de punta a punta), `churn_watcher_daily` |
| `scripts/` | `sql.sh`/`run_sql.py` (SQL local), `run_nb.sh` (un notebook como job serverless), `sync_core.sh`, `configure_app.py` |
| `tests/` | Tests herméticos del núcleo + guardia de drift entre `src/` y la copia de Agent Bricks |

## Inicio rápido (instructor)

Workspace de referencia: `https://oneenvazure.azuredatabricks.net` (perfil CLI `oneenv-finops`).

```bash
# 0. auth + catálogo (en este workspace el catálogo se crea en la UI con "Default Storage": bancobricks_agents)
databricks auth login --host https://oneenvazure.azuredatabricks.net --profile oneenv-finops

# 1. notebooks + jobs, setup y verificación completa (~45 min, sobre todo agents.deploy)
databricks bundle deploy -p oneenv-finops
databricks bundle run workshop_setup -p oneenv-finops
databricks bundle run workshop_build -p oneenv-finops

# 2. App de Agent Bricks (Path A)
scripts/sync_core.sh
UV_INDEX_URL=https://pypi-proxy.cloud.databricks.com/simple/ uv run --with databricks-sdk scripts/configure_app.py
cd churn_watcher_agentbricks && agentbricks -p oneenv-finops dev     # inner loop, http://localhost:8000
agentbricks -p oneenv-finops deploy                                   # Databricks App + memoria en Lakebase

# 3. Slack (opcional; sin el secreto el publicador corre en DRY RUN)
databricks secrets put-secret bancobricks_agents slack_webhook_url -p oneenv-finops   # pega la URL del webhook

# 4. tests
cd churn_watcher_agentbricks && uv run pytest -q ../tests tests
```

**Proxy de PyPI:** el cómputo serverless del workspace instala desde PyPI público (no alcanza el proxy). Desde la laptop, donde
PyPI público puede estar bloqueado, usa `UV_INDEX_URL=https://pypi-proxy.cloud.databricks.com/simple/` (y `--pip-index-url` en
`agentbricks deploy` si el build de la App lo necesita).

**Acceso de co-instructores:** `instructor1@example.com`, `instructor2@example.com` y `instructor3@example.com` tienen `CAN_MANAGE` en todos los recursos del bundle (`databricks.yml`),
`ALL PRIVILEGES` + `MANAGE` en el catálogo, y el setup / notebook 07 le dan `CAN_MANAGE` en el warehouse, el espacio de Genie, el
endpoint de Vector Search, el experimento de MLflow, el serving endpoint, la App y el secret scope (`course.grant_workshop_access`).
Para agregar a otra persona: widget `co_instructors` del setup y `permissions:` en `databricks.yml`.

Requisitos: Unity Catalog, serverless, Foundation Model APIs (`databricks-claude-sonnet-5`, embeddings
`databricks-qwen3-embedding-0-6b` o `databricks-gte-large-en`), Vector Search, Genie, MCP administrado, Agent Bricks / Lakebase
(previews "Managed MCP Servers" y "Agent Memory Sessions").

Versiones fijadas: `mlflow==3.18.0`, `langgraph==1.2.22`, `databricks-langchain==0.21.0`, `databricks-agents==1.13.0`,
`databricks-sdk==0.170.0`, `databricks-agentbricks>=0.11.0`.
