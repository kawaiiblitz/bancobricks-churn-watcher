# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:22px 26px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC   <div style="font-size:12px;letter-spacing:2px;opacity:.85;">BANCOBRICKS × DATABRICKS · TALLER DE AGENTES · SETUP DEL INSTRUCTOR</div>
# MAGIC   <div style="font-size:28px;font-weight:800;margin-top:6px;">00 · Setup — entorno del Churn Watcher</div>
# MAGIC   <div style="font-size:15px;opacity:.92;margin-top:6px;">Ejecutar una vez antes de la sesión (≈22 min la primera vez por el endpoint de Vector Search, ≈4 min después). Idempotente: se puede volver a correr sin problema.</div>
# MAGIC </div>
# MAGIC
# MAGIC Este notebook es el equivalente al *Classroom-Setup* de Databricks Academy. Crea todo lo que usa el taller:
# MAGIC
# MAGIC | Paso | Crea | Se usa en |
# MAGIC |---|---|---|
# MAGIC | A | Esquemas `bb_silver`, `bb_gold`, `bb_ml`, `agent_tools`, `agents` + datos sintéticos con **5 anomalías inyectadas** (ground truth) | todos |
# MAGIC | B | Modelo de churn (scikit-learn) registrado en UC `bb_ml.churn_model@champion` + scores `bb_gold.customer_churn_scores` | 03, 04 |
# MAGIC | C | Funciones UC `detect_churn_anomalies`, `decompose_churn_change`, `get_business_context`, `get_at_risk_customers` | 02, 03 |
# MAGIC | D | Metric Views `mv_retention_kpis`, `mv_churn_risk`, documentos de conocimiento, cola `alert_drafts` | 03, 04, 07 |
# MAGIC | E | Endpoint + índice de Vector Search sobre los documentos | 03 |
# MAGIC | F | Espacio de Genie sobre las metric views (creado **por API**) | 03 |
# MAGIC | G | Tabla `course_config` con todos los ids, leída por los demás notebooks | todos |
# MAGIC | H | Checkpoints: el detector encuentra las anomalías inyectadas y nada más | — |
# MAGIC | I | Grants de mínimo privilegio para las identidades del agente (SP del endpoint, SP de la App) | 04, 07 |
# MAGIC | J | Acceso completo para co-instructores (por defecto `instructor1@example.com`, `instructor2@example.com` y `instructor3@example.com`) a todos los recursos | — |
# MAGIC
# MAGIC *BancoBricks es un banco ficticio. Todos los datos son sintéticos.*

# COMMAND ----------

# MAGIC %md
# MAGIC ## REQUERIDO · Cómputo
# MAGIC Cómputo **serverless** de notebooks (probado en el ambiente serverless 4). El instructor debe poder crear esquemas en el catálogo,
# MAGIC un endpoint de Vector Search y un espacio de Genie. El catálogo `bancobricks_agents` debe existir (en este workspace se crea desde la
# MAGIC UI con *Default Storage*). El cómputo serverless instala paquetes desde PyPI público; el proxy de PyPI de Databricks
# MAGIC (`https://pypi-proxy.cloud.databricks.com/simple/`) solo se usa desde la laptop (uv, `agentbricks dev/deploy`).

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0 databricks-sdk==0.170.0 scikit-learn
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "bancobricks_agents", "Catalog")
dbutils.widgets.text("warehouse_id", "", "SQL warehouse id (vacío = bancobricks-workshop-wh o el primero serverless)")
dbutils.widgets.text("vs_endpoint", "bancobricks_agents_vs", "Vector Search endpoint")
dbutils.widgets.text("embedding_endpoint", "databricks-qwen3-embedding-0-6b", "Embedding endpoint (multilingüe)")
dbutils.widgets.text("llm_endpoint", "databricks-claude-sonnet-5", "LLM serving endpoint")
dbutils.widgets.text("judge_endpoint", "databricks-claude-sonnet-5", "Judge endpoint (evaluación)")
dbutils.widgets.text("agent_principals", "", "Application ids de los SP del agente (separados por coma, opcional)")
dbutils.widgets.text("co_instructors", "instructor1@example.com,instructor2@example.com,instructor3@example.com", "Co-instructores con acceso total (separados por coma)")

import os, sys, time, json
sys.path.insert(0, os.path.abspath("./Includes"))
import course
from databricks.sdk import WorkspaceClient

CATALOG = dbutils.widgets.get("catalog")
w = WorkspaceClient()
_whs = list(w.warehouses.list())
WAREHOUSE_ID = (dbutils.widgets.get("warehouse_id")
                or next((x.id for x in _whs if x.name == "bancobricks-workshop-wh"), None)
                or next(x.id for x in _whs if x.enable_serverless_compute))
VS_ENDPOINT = dbutils.widgets.get("vs_endpoint")
VS_INDEX = f"{CATALOG}.bb_gold.knowledge_index"
ME = w.current_user.me().user_name
CO_INSTRUCTORS = [p.strip() for p in dbutils.widgets.get("co_instructors").split(",") if p.strip()]
print(f"catalog={CATALOG}  warehouse={WAREHOUSE_ID}  user={ME}  co_instructors={CO_INSTRUCTORS}")

# COMMAND ----------

# MAGIC %md ## A · Datos sintéticos + ground truth

# COMMAND ----------

spark.sql(f"USE CATALOG {CATALOG}")
course.run_sql_file(spark, "01_data.sql", CATALOG)
display(spark.sql(f"SELECT * FROM {CATALOG}.bb_gold.injected_anomalies ORDER BY anomaly_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## B · Modelo de churn → Unity Catalog → scores diarios
# MAGIC Un modelo clásico de ML (gradient boosting) entrenado sobre `bb_ml.churn_features`. El agente **no** ve las features ni la PII:
# MAGIC solo la tabla de scores `bb_gold.customer_churn_scores` (con `customer_ref` anónimo), a través de la función `get_at_risk_customers`.

# COMMAND ----------

import mlflow
import churn_model
EXPERIMENT = f"/Users/{ME}/bancobricks_churn_watcher"
mlflow.set_experiment(EXPERIMENT)
ml = churn_model.train_and_score(spark, CATALOG)
print(ml)
display(spark.sql(f"""SELECT region, segment, risk_tier, count(*) AS customers, round(avg(churn_score), 3) AS avg_score
                      FROM {CATALOG}.bb_gold.customer_churn_scores GROUP BY ALL ORDER BY region, segment, risk_tier"""))

# COMMAND ----------

# MAGIC %md ## C · Herramientas gobernadas (funciones UC)

# COMMAND ----------

course.run_sql_file(spark, "02_tools.sql", CATALOG)
display(spark.sql(f"""SELECT routine_name, data_type, left(comment, 120) AS comment FROM system.information_schema.routines
                      WHERE routine_catalog = '{CATALOG}' AND routine_schema = 'agent_tools' ORDER BY routine_name"""))

# COMMAND ----------

# MAGIC %md ## D · Metric Views, documentos de conocimiento y la cola de borradores

# COMMAND ----------

course.run_sql_file(spark, "03_semantic_and_state.sql", CATALOG)
display(spark.sql(f"""SELECT region, MEASURE(account_closures) AS closures, MEASURE(closure_rate_bps) AS closure_rate_bps
                      FROM {CATALOG}.bb_gold.mv_retention_kpis WHERE event_date = DATE'2026-12-07' GROUP BY region ORDER BY closures DESC"""))

# COMMAND ----------

# MAGIC %md ## E · Endpoint de Vector Search + índice delta-sync (embeddings administrados)

# COMMAND ----------

from databricks.sdk.service.vectorsearch import (DeltaSyncVectorIndexSpecRequest, EmbeddingSourceColumn,
                                                  EndpointType, PipelineType, VectorIndexType)

if VS_ENDPOINT not in [e.name for e in w.vector_search_endpoints.list_endpoints()]:
    w.vector_search_endpoints.create_endpoint(name=VS_ENDPOINT, endpoint_type=EndpointType.STANDARD)
    print("created endpoint", VS_ENDPOINT)
for i in range(60):
    ep = w.vector_search_endpoints.get_endpoint(VS_ENDPOINT)
    if ep.endpoint_status and ep.endpoint_status.state and ep.endpoint_status.state.value == "ONLINE":
        break
    print("waiting for VS endpoint...", ep.endpoint_status.state if ep.endpoint_status else None)
    time.sleep(20)

def create_index(embedding_endpoint):
    w.vector_search_indexes.create_index(
        name=VS_INDEX, endpoint_name=VS_ENDPOINT, primary_key="doc_id", index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
            source_table=f"{CATALOG}.bb_gold.knowledge_docs", pipeline_type=PipelineType.TRIGGERED,
            embedding_source_columns=[EmbeddingSourceColumn(name="content", embedding_model_endpoint_name=embedding_endpoint)],
            columns_to_sync=["doc_id", "doc_type", "title", "content"]))
    print("created index", VS_INDEX, "with", embedding_endpoint)

try:
    w.vector_search_indexes.get_index(VS_INDEX)
    w.vector_search_indexes.sync_index(VS_INDEX)
    print("index exists → sync triggered")
except Exception:
    try:
        create_index(dbutils.widgets.get("embedding_endpoint"))
    except Exception as e:   # multilingual endpoint not supported for managed embeddings → English GTE
        print("fallback to databricks-gte-large-en:", str(e)[:150])
        create_index("databricks-gte-large-en")

# COMMAND ----------

# Esperar a que el índice responda (primera creación: 5-10 min mientras se aprovisiona el endpoint).
for i in range(60):
    st = w.vector_search_indexes.get_index(VS_INDEX).status
    if st.ready:
        break
    print(f"waiting for index... {st.message[:110] if st.message else ''}")
    time.sleep(20)
r = w.vector_search_indexes.query_index(index_name=VS_INDEX, columns=["doc_id", "title"],
                                        query_text="¿qué oferta de retención aplica si el cliente se va por comisiones?", num_results=3)
print("ready:", st.ready, "| top hits:", r.result.data_array)

# COMMAND ----------

# MAGIC %md
# MAGIC ## F · Espacio de Genie sobre las metric views (por API)
# MAGIC La API *create space* de Genie recibe un JSON `serialized_space`. Detalles que aprendimos al construir el taller:
# MAGIC `data_sources.tables` **debe ir ordenado por identifier**, y los ids de preguntas de ejemplo e instrucciones son strings de 32 hex.

# COMMAND ----------

GENIE_TITLE = "BancoBricks Churn Watcher - KPIs de retención"
existing = [s for s in (w.api_client.do("GET", "/api/2.0/genie/spaces").get("spaces") or []) if s.get("title") == GENIE_TITLE]
if existing:
    GENIE_SPACE_ID = existing[0]["space_id"]
    print("Genie space exists:", GENIE_SPACE_ID)
else:
    serialized = {
        "version": 1,
        "config": {"sample_questions": [
            {"id": "a1b2c3d4e5f60718293a4b5c6d7e8f90", "question": ["¿Cuántos cierres de cuenta hubo por región la semana pasada?"]},
            {"id": "b1b2c3d4e5f60718293a4b5c6d7e8f90", "question": ["¿Cómo evolucionaron las cancelaciones de tarjeta del segmento premium en los últimos 30 días?"]},
            {"id": "d1b2c3d4e5f60718293a4b5c6d7e8f90", "question": ["¿Qué porcentaje de clientes payroll de Monterrey está en riesgo alto?"]}]},
        "data_sources": {"tables": sorted([{"identifier": f"{CATALOG}.bb_gold.{t}"} for t in
                                           ("mv_retention_kpis", "mv_churn_risk", "business_events")], key=lambda t: t["identifier"])},
        "instructions": {"text_instructions": [{"id": "c1b2c3d4e5f60718293a4b5c6d7e8f90", "content": [
            "Respondes preguntas sobre los KPIs de retención de BancoBricks usando solo las metric views y el calendario de negocio. "
            "Los datos terminan el 2026-12-07. Redondea montos en MXN a millones con un decimal. Responde en español. "
            "Nunca devuelvas datos a nivel cliente."]}]},
    }
    resp = w.api_client.do("POST", "/api/2.0/genie/spaces", body={
        "title": GENIE_TITLE, "warehouse_id": WAREHOUSE_ID, "serialized_space": json.dumps(serialized),
        "description": "KPIs de retención gobernados (metric views) y riesgo de churn para el taller de agentes Churn Watcher."})
    GENIE_SPACE_ID = resp["space_id"]
    print("Genie space created:", GENIE_SPACE_ID)

# COMMAND ----------

# MAGIC %md ## G · Guardar la configuración del taller

# COMMAND ----------

course.save_config(spark, CATALOG, {
    "warehouse_id": WAREHOUSE_ID, "genie_space_id": GENIE_SPACE_ID, "vs_endpoint": VS_ENDPOINT, "vs_index": VS_INDEX,
    "llm_endpoint": dbutils.widgets.get("llm_endpoint"), "judge_endpoint": dbutils.widgets.get("judge_endpoint"),
    "experiment": EXPERIMENT, "uc_model": f"{CATALOG}.agents.churn_watcher", "serving_endpoint": "churn-watcher",
    "churn_model": ml["uc_model"], "churn_model_auc": str(ml["auc"]),
    "slack_connection": "slack_bancobricks", "secret_scope": "bancobricks_agents", "instructor": ME,
    "co_instructors": ",".join(CO_INSTRUCTORS),
})
display(spark.sql(f"SELECT * FROM {course.config_table(CATALOG)} ORDER BY key"))

# COMMAND ----------

# MAGIC %md ## H · Checkpoints — el detector encuentra las anomalías inyectadas (y solo esas)

# COMMAND ----------

checks = {
    "A1 Monterrey payroll closures (week)": ("account_closures",   "week", "2026-12-01", "Monterrey"),
    "A2 App outage complaints (day)":       ("complaints",         "day",  "2026-11-25", "ALL"),
    "A3 CDMX young closures (day)":         ("account_closures",   "day",  "2026-11-26", "CDMX"),
    "A4 Premium card cancellations (week)": ("card_cancellations", "week", "2026-11-24", "ALL"),
    "A5 Shopping weekend transfers (day)":  ("transfers_out_mxn",  "day",  "2026-11-13", "ALL"),
}
ok = True
for name, (kpi, grain, start, scope) in checks.items():
    n = spark.sql(f"""SELECT count(*) AS n FROM {CATALOG}.agent_tools.detect_churn_anomalies('{kpi}', '{grain}', DATE'2026-11-01', DATE'2026-12-07')
                      WHERE scope_value = '{scope}' AND direction = 'spike' AND CAST(episode_start AS DATE) = DATE'{start}'""").first().n
    print(("✅" if n else "❌"), name)
    ok &= n > 0
# no false positives before the injected window, any KPI, day grain
fp = spark.sql(" UNION ALL ".join(
    f"SELECT * FROM {CATALOG}.agent_tools.detect_churn_anomalies('{k}', 'day', DATE'2026-09-07', DATE'2026-11-10')"
    for k in ("account_closures", "card_cancellations", "complaints", "transfers_out_mxn", "new_accounts"))).count()
print(("✅" if fp == 0 else "❌"), f"no false positives before 2026-11-11 (found {fp})")
top = spark.sql(f"SELECT count(*) AS n FROM {CATALOG}.agent_tools.get_at_risk_customers('Monterrey', 'payroll', 10)").first().n
print(("✅" if top == 10 else "❌"), f"get_at_risk_customers returns 10 rows (got {top})")
assert ok and fp == 0 and top == 10, "Setup checkpoints failed"
print("\nSetup complete. Reset state for a fresh demo with: DELETE FROM", f"{CATALOG}.agent_tools.alert_drafts")

# COMMAND ----------

# MAGIC %md
# MAGIC ## I · Grants para las identidades del agente
# MAGIC `CREATE OR REPLACE FUNCTION/TABLE` **borra los grants existentes**, así que cada corrida del setup los vuelve a aplicar. Principals = los
# MAGIC application ids del service principal del endpoint y del service principal de la App de Agent Bricks (`databricks apps get <app>`).

# COMMAND ----------

principals = [p.strip() for p in (dbutils.widgets.get("agent_principals") or course.load_config(spark, CATALOG).get("agent_principals", "")).split(",") if p.strip()]
text = (course.INCLUDES / "sql" / "04_agent_grants.sql").read_text()
for p in principals:
    for stmt in course.split_statements(text):
        spark.sql(stmt.replace("{catalog}", CATALOG).replace("{principal}", p))
    print("granted:", p)
if principals:
    course.save_config(spark, CATALOG, {"agent_principals": ",".join(principals)})
else:
    print("no agent principals configured yet (set the widget once the SPs exist)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## J · Acceso de co-instructores a TODOS los recursos del taller
# MAGIC Catálogo (UC grants), warehouse, espacio de Genie, endpoint de Vector Search, experimento de MLflow, secret scope, carpeta del bundle
# MAGIC y — si ya existen — el serving endpoint y la App. `course.grant_workshop_access` es idempotente; el notebook 07 lo vuelve a llamar
# MAGIC después de desplegar.

# COMMAND ----------

text = (course.INCLUDES / "sql" / "05_workshop_access.sql").read_text()
for p in CO_INSTRUCTORS:
    for stmt in course.split_statements(text):
        spark.sql(stmt.replace("{catalog}", CATALOG).replace("{principal}", p))
report = course.grant_workshop_access(w, CO_INSTRUCTORS, course.load_config(spark, CATALOG), bundle_root=str(course.REPO))
for row in report:
    print(row)
