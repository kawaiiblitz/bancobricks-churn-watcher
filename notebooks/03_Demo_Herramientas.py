# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:22px 26px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC   <div style="font-size:12px;letter-spacing:2px;opacity:.85;">BANCOBRICKS × DATABRICKS · TALLER DE AGENTES · BLOQUE 3 DE 7 · 22 MIN</div>
# MAGIC   <div style="font-size:28px;font-weight:800;margin-top:6px;">Demo · Dar herramientas al agente</div>
# MAGIC   <div style="font-size:15px;opacity:.92;margin-top:6px;">Funciones de Unity Catalog, SQL sobre Metric Views, un modelo de churn como herramienta, Vector Search, Genie y servidores MCP administrados</div>
# MAGIC </div>
# MAGIC
# MAGIC ## Overview
# MAGIC Un agente es tan bueno como sus herramientas. Para Churn Watcher queremos herramientas que sean **gobernadas** (permisos de Unity Catalog,
# MAGIC linaje, auditoría), **determinísticas** donde importan las matemáticas (la detección de anomalías es SQL, no adivinanza del LLM) y
# MAGIC **reutilizables** (la misma función sirve al agente, a Genie, a un dashboard o a una alerta SQL).
# MAGIC
# MAGIC ## Objetivos de aprendizaje
# MAGIC 1. Inspeccionar y llamar las **funciones UC** de Churn Watcher y exponerlas a LangGraph con `UCFunctionToolkit`.
# MAGIC 2. Demostrar que **la descripción de la herramienta es la API**: degradar un COMMENT y ver cómo el agente la usa mal.
# MAGIC 3. Consultar las **Metric Views** con SQL y a través de un **espacio de Genie** usado como herramienta.
# MAGIC 4. Agregar recuperación con **Vector Search** sobre la base de conocimiento (definiciones, runbook, playbook de retención).
# MAGIC 5. Consumir herramientas mediante los **servidores MCP administrados** de Databricks y saber cuándo usar MCP externo.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## Mapa de herramientas
# MAGIC Todo lo que el agente puede tocar, y lo que solo puede leer. El agente nunca llega a las tablas silver ni a la PII; la única escritura es un borrador para aprobación humana.
# MAGIC <svg viewBox="0 0 760 440" width="760" role="img" aria-labelledby="mt1 md1" style="font-family:system-ui,sans-serif;max-width:100%">
# MAGIC <title id="mt1">Mapa de herramientas de Churn Watcher</title><desc id="md1">El agente en el centro; cuatro herramientas de lectura alrededor (funciones UC, Genie, Vector Search) con sus datos gobernados, y una sola herramienta de escritura, propose_retention_alert, que solo deja un borrador en alert_drafts.</desc>
# MAGIC <defs><marker id="ma" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#13315C"/></marker><marker id="mr" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#B23A20"/></marker></defs>
# MAGIC <rect x="20" y="8" width="14" height="14" rx="3" fill="#2E6B4F"/><text x="40" y="20" font-size="12" fill="#333">lectura (herramienta)</text>
# MAGIC <rect x="200" y="8" width="14" height="14" rx="3" fill="#e8edf5" stroke="#13315C"/><text x="220" y="20" font-size="12" fill="#333">datos gobernados</text>
# MAGIC <rect x="370" y="8" width="14" height="14" rx="3" fill="#B23A20"/><text x="390" y="20" font-size="12" fill="#333">escritura (única)</text>
# MAGIC <line x1="240" y1="72" x2="296" y2="196" stroke="#13315C" stroke-width="2" marker-end="url(#ma)"/>
# MAGIC <line x1="520" y1="72" x2="464" y2="196" stroke="#13315C" stroke-width="2" marker-end="url(#ma)"/>
# MAGIC <line x1="240" y1="322" x2="296" y2="232" stroke="#13315C" stroke-width="2" marker-end="url(#ma)"/>
# MAGIC <line x1="520" y1="322" x2="464" y2="232" stroke="#13315C" stroke-width="2" marker-end="url(#ma)"/>
# MAGIC <line x1="130" y1="104" x2="130" y2="150" stroke="#888" stroke-width="1.5" stroke-dasharray="4 3"/>
# MAGIC <line x1="630" y1="104" x2="630" y2="150" stroke="#888" stroke-width="1.5" stroke-dasharray="4 3"/>
# MAGIC <line x1="130" y1="354" x2="130" y2="370" stroke="#888" stroke-width="1.5" stroke-dasharray="4 3"/>
# MAGIC <line x1="630" y1="354" x2="630" y2="370" stroke="#888" stroke-width="1.5" stroke-dasharray="4 3"/>
# MAGIC <line x1="380" y1="237" x2="380" y2="288" stroke="#B23A20" stroke-width="2" marker-end="url(#mr)"/>
# MAGIC <line x1="380" y1="346" x2="380" y2="378" stroke="#B23A20" stroke-width="2" marker-end="url(#mr)"/>
# MAGIC <text x="250" y="116" font-size="11" fill="#555">UCFunctionToolkit / MCP</text>
# MAGIC <text x="388" y="268" font-size="11" fill="#B23A20">borrador</text>
# MAGIC <rect x="20" y="40" width="220" height="64" rx="8" fill="#2E6B4F" stroke="#2E6B4F"/>
# MAGIC <text x="130.0" y="69" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">UC · detect_churn_anomalies</text>
# MAGIC <text x="130.0" y="85" text-anchor="middle" font-size="12" fill="#eef">decompose · get_business_context</text>
# MAGIC <rect x="520" y="40" width="220" height="64" rx="8" fill="#2E6B4F" stroke="#2E6B4F"/>
# MAGIC <text x="630.0" y="69" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">UC · get_at_risk_customers</text>
# MAGIC <text x="630.0" y="85" text-anchor="middle" font-size="12" fill="#eef">clientes en riesgo + oferta</text>
# MAGIC <rect x="20" y="290" width="220" height="64" rx="8" fill="#2E6B4F" stroke="#2E6B4F"/>
# MAGIC <text x="130.0" y="319" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">Genie · espacio de KPIs</text>
# MAGIC <text x="130.0" y="335" text-anchor="middle" font-size="12" fill="#eef">ask_genie → SQL sobre metric views</text>
# MAGIC <rect x="520" y="290" width="220" height="64" rx="8" fill="#2E6B4F" stroke="#2E6B4F"/>
# MAGIC <text x="630.0" y="319" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">Vector Search · search_bank_knowledge</text>
# MAGIC <text x="630.0" y="335" text-anchor="middle" font-size="12" fill="#eef">definiciones, runbook, playbook</text>
# MAGIC <rect x="20" y="150" width="220" height="50" rx="8" fill="#e8edf5" stroke="#13315C"/>
# MAGIC <text x="130.0" y="172" text-anchor="middle" font-size="14" font-weight="700" fill="#13315C">bb_gold.fact_churn_daily</text>
# MAGIC <text x="130.0" y="188" text-anchor="middle" font-size="12" fill="#13315C">bb_gold.business_events</text>
# MAGIC <rect x="520" y="150" width="220" height="50" rx="8" fill="#e8edf5" stroke="#13315C"/>
# MAGIC <text x="630.0" y="172" text-anchor="middle" font-size="14" font-weight="700" fill="#13315C">bb_gold.customer_churn_scores</text>
# MAGIC <text x="630.0" y="188" text-anchor="middle" font-size="12" fill="#13315C">← bb_ml.churn_model@champion</text>
# MAGIC <rect x="20" y="370" width="220" height="50" rx="8" fill="#e8edf5" stroke="#13315C"/>
# MAGIC <text x="130.0" y="392" text-anchor="middle" font-size="14" font-weight="700" fill="#13315C">bb_gold.mv_retention_kpis</text>
# MAGIC <text x="130.0" y="408" text-anchor="middle" font-size="12" fill="#13315C">bb_gold.mv_churn_risk</text>
# MAGIC <rect x="520" y="370" width="220" height="50" rx="8" fill="#e8edf5" stroke="#13315C"/>
# MAGIC <text x="630.0" y="392" text-anchor="middle" font-size="14" font-weight="700" fill="#13315C">bb_gold.knowledge_index</text>
# MAGIC <text x="630.0" y="408" text-anchor="middle" font-size="12" fill="#13315C">← knowledge_docs (ES)</text>
# MAGIC <rect x="290" y="196" width="180" height="40" rx="8" fill="#13315C" stroke="#13315C"/>
# MAGIC <text x="380.0" y="221" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">Churn Watcher · LLM</text>
# MAGIC <rect x="290" y="288" width="180" height="58" rx="8" fill="#B23A20" stroke="#B23A20"/>
# MAGIC <text x="380.0" y="314" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">propose_retention_alert</text>
# MAGIC <text x="380.0" y="330" text-anchor="middle" font-size="12" fill="#eef">único write · borrador</text>
# MAGIC <rect x="290" y="378" width="180" height="50" rx="8" fill="#e8edf5" stroke="#13315C"/>
# MAGIC <text x="380.0" y="400" text-anchor="middle" font-size="14" font-weight="700" fill="#13315C">agent_tools.alert_drafts</text>
# MAGIC <text x="380.0" y="416" text-anchor="middle" font-size="12" fill="#13315C">aprobación humana</text>
# MAGIC </svg>

# COMMAND ----------

# MAGIC %md ## A · Setup del taller

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0 langgraph==1.2.22 databricks-langchain==0.21.0 databricks-agents==1.13.0 databricks-sdk==0.170.0 nest_asyncio
# MAGIC %restart_python

# COMMAND ----------

import os, sys, json
sys.path.insert(0, os.path.abspath("./Includes"))
import course
cfg = course.setup(spark, dbutils)
CATALOG = cfg["catalog"]
import mlflow
mlflow.set_experiment(cfg["experiment"])
mlflow.langchain.autolog()

from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks
from churn_watcher_core import Settings, build_graph, system_prompt
w = WorkspaceClient()
settings = Settings()
llm = ChatDatabricks(endpoint=settings.llm_endpoint)
PROMPT = system_prompt("v2", as_of_date=settings.as_of_date, data_end_date=settings.data_end_date)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## B · Funciones de Unity Catalog: herramientas gobernadas y deterministas
# MAGIC
# MAGIC | Función | Pregunta que responde | Por qué una función UC |
# MAGIC |---|---|---|
# MAGIC | `detect_churn_anomalies(kpi, grain, start_date, end_date, z_threshold)` | *¿Hay algo inusual?* z-score contra la misma ranura de las 4 semanas previas, fusionado en **episodios** | matemáticas en SQL, misma respuesta siempre |
# MAGIC | `decompose_churn_change(kpi, grain, period_start, dimension, region_filter)` | *¿De dónde viene?* contribución de cada región, segmento, canal o rango de edad | reutilizable por Genie y dashboards |
# MAGIC | `get_business_context(start_ts, end_ts)` | *¿Por qué?* cambios de comisiones, caídas de la app, competidores, temporadas | un solo calendario gobernado |
# MAGIC | **`get_at_risk_customers(region, segment, top_n)`** · NUEVA | *¿A quién debemos llamar?* clientes con mayor probabilidad de churn y la oferta de retención recomendada | score de un modelo de ML, sin PII |
# MAGIC
# MAGIC ### B1. Leer la función como la leerá el LLM: los COMMENTs

# COMMAND ----------

display(spark.sql(f"""SELECT routine_name, data_type, left(comment, 160) AS comment
                      FROM system.information_schema.routines
                      WHERE routine_catalog = '{CATALOG}' AND routine_schema = 'agent_tools' ORDER BY routine_name"""))

# COMMAND ----------

display(spark.sql(f"DESCRIBE FUNCTION EXTENDED {CATALOG}.agent_tools.detect_churn_anomalies"))

# COMMAND ----------

# MAGIC %md ### B2. Llamarla directamente (es solo SQL)

# COMMAND ----------

display(spark.sql(f"""SELECT * FROM {CATALOG}.agent_tools.detect_churn_anomalies('account_closures', 'week', DATE'2026-11-01', DATE'2026-12-07')"""))

# COMMAND ----------

display(spark.sql(f"""SELECT * FROM {CATALOG}.agent_tools.decompose_churn_change('account_closures', 'week', TIMESTAMP'2026-12-01 00:00:00', 'segment', 'Monterrey')"""))

# COMMAND ----------

# MAGIC %md
# MAGIC **Léelo como lo leerá el agente:** en Monterrey, la semana del 1 al 7 de diciembre tuvo 9,102 cierres de cuenta contra una base de ~7,800,
# MAGIC y el segmento `payroll` explica ~94 % del cambio (columna `contribution_pct`), mientras los demás segmentos casi no se mueven.
# MAGIC Esa fila *es* la señal de causa raíz.
# MAGIC
# MAGIC ### B3. Exponer las funciones UC como herramientas de LangChain

# COMMAND ----------

from databricks_langchain import UCFunctionToolkit
uc_tools = UCFunctionToolkit(function_names=settings.uc_function_names).tools
for t in uc_tools:
    print(f"{t.name}\n   args: {list(t.args)}\n   desc: {t.description[:160]}...\n")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B4. La herramienta nueva: `get_at_risk_customers` y el modelo de churn
# MAGIC Las tres primeras funciones dicen **qué** pasó. La cuarta dice **a quién** llamar. Su número sale de un modelo de ML clásico:
# MAGIC
# MAGIC | Pieza | Qué es |
# MAGIC |---|---|
# MAGIC | **Datos de entrenamiento** | `bb_ml.churn_features`: 50 mil clientes con la etiqueta `churned_90d` (≈ 6.6 % se fue en 90 días) y 14 features: antigüedad, productos, saldo y su tendencia, logins, quejas, comisiones cobradas, gasto con tarjeta, transferencias a fintechs… |
# MAGIC | **Modelo** | Gradient boosting (`HistGradientBoostingClassifier` de scikit-learn) dentro de un pipeline con one-hot de región, segmento, rango de edad y canal principal |
# MAGIC | **Registro** | Unity Catalog: `bancobricks_agents.bb_ml.churn_model`, con el alias **`@champion`** que apunta a la versión en producción |
# MAGIC | **Scoring diario** | Por lote → `bb_gold.customer_churn_scores`: `customer_ref` (hash anónimo), `churn_score` (0 a 1), `risk_tier` y `main_driver` |
# MAGIC | **Niveles de riesgo** | `high` ≥ 0.20 · `medium` ≥ 0.08 · `low` el resto (la tasa base es ≈ 6.5 %) |
# MAGIC | **Driver principal** | El mayor aporte entre cinco drivers del playbook: `fees`, `service_issues`, `competitor_rates`, `rewards`, `low_engagement`. Es una **heurística de negocio** sobre las features, no una explicación formal del modelo |
# MAGIC | **Oferta** | La función cruza el driver y el segmento con `bb_gold.retention_offers` (O01 a O07) y devuelve la oferta, su costo máximo y el nivel de aprobación |
# MAGIC
# MAGIC El agente **nunca** ve `bb_ml` ni `bb_silver`: la PII (nombre, correo, teléfono) vive solo en `bb_silver` y no tiene ningún grant para el agente.
# MAGIC Por eso `get_at_risk_customers` devuelve únicamente `customer_ref`.

# COMMAND ----------

from mlflow import MlflowClient
try:
    mv = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(cfg["churn_model"], "champion")
    print(f"{cfg['churn_model']}@champion → versión {mv.version} · AUC de prueba {cfg.get('churn_model_auc')}")
except Exception as e:
    print("No se pudo leer el alias @champion:", str(e)[:150])

display(spark.sql(f"""SELECT region, risk_tier, count(*) AS customers, round(avg(churn_score), 3) AS avg_score
                      FROM {CATALOG}.bb_gold.customer_churn_scores WHERE segment = 'payroll' AND region = 'Monterrey'
                      GROUP BY ALL ORDER BY risk_tier"""))

# COMMAND ----------

display(spark.sql(f"SELECT * FROM {CATALOG}.agent_tools.get_at_risk_customers('Monterrey', 'payroll', 10)"))

# COMMAND ----------

# MAGIC %md
# MAGIC **Léelo como lo leerá el agente:** cada fila es un `customer_ref` anónimo con su score, su driver y la oferta recomendada.
# MAGIC Las columnas `segment_customers_scored` y `segment_high_risk_pct` dimensionan el problema: cuántos clientes evaluamos en ese
# MAGIC segmento y qué porcentaje está en riesgo alto (en Monterrey payroll: unos 3 mil clientes y ~10 % en riesgo alto). La recomendación es un borrador: una persona aprueba cualquier acción.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B5. Experimento en vivo: la descripción es la API
# MAGIC Le damos al agente **la misma función** dos veces: una con sus COMMENTs reales y otra con COMMENTs vagos, de los que muchos equipos
# MAGIC publican (`"Runs a query."` en la función y `"Input value."` en cada parámetro). Mismo modelo, misma pregunta:
# MAGIC *"¿Subieron las bajas de clientes en Monterrey la última semana?"*. Fíjate en que la pregunta usa el lenguaje del negocio (*bajas*),
# MAGIC y el parámetro `kpi` solo acepta valores de una lista.
# MAGIC <b>Lo mismo, en una imagen:</b>
# MAGIC <svg viewBox="0 0 760 150" width="760" role="img" aria-labelledby="ct1 cd1" style="font-family:system-ui,sans-serif;max-width:100%">
# MAGIC <title id="ct1">COMMENT real frente a COMMENT vago</title><desc id="cd1">Con el COMMENT real el modelo elige account_closures y week y encuentra el pico; con un COMMENT vago inventa churn y daily y la función devuelve cero filas.</desc>
# MAGIC <defs><marker id="cg" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#2E6B4F"/></marker><marker id="cr" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#B23A20"/></marker></defs>
# MAGIC <text x="10" y="32" font-size="13" font-weight="700" fill="#2E6B4F">COMMENT real</text><text x="10" y="110" font-size="13" font-weight="700" fill="#B23A20">COMMENT vago</text>
# MAGIC <rect x="150" y="12" width="170" height="40" rx="8" fill="#e8edf5" stroke="#13315C"/>
# MAGIC <text x="235.0" y="37" text-anchor="middle" font-size="14" font-weight="700" fill="#13315C">«bajas de clientes»</text>
# MAGIC <rect x="150" y="90" width="170" height="40" rx="8" fill="#e8edf5" stroke="#13315C"/>
# MAGIC <text x="235.0" y="115" text-anchor="middle" font-size="14" font-weight="700" fill="#13315C">«bajas de clientes»</text>
# MAGIC <line x1="320" y1="32" x2="380" y2="32" stroke="#2E6B4F" stroke-width="2" marker-end="url(#cg)"/>
# MAGIC <line x1="320" y1="110" x2="380" y2="110" stroke="#B23A20" stroke-width="2" marker-end="url(#cr)"/>
# MAGIC <rect x="385" y="8" width="170" height="48" rx="8" fill="#2E6B4F" stroke="#2E6B4F"/>
# MAGIC <text x="470.0" y="29" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">kpi = account_closures</text>
# MAGIC <text x="470.0" y="45" text-anchor="middle" font-size="12" fill="#eef">grain = week</text>
# MAGIC <rect x="385" y="86" width="170" height="48" rx="8" fill="#B23A20" stroke="#B23A20"/>
# MAGIC <text x="470.0" y="107" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">kpi = churn · grain = daily</text>
# MAGIC <text x="470.0" y="123" text-anchor="middle" font-size="12" fill="#eef">valores que no existen</text>
# MAGIC <line x1="555" y1="32" x2="600" y2="32" stroke="#2E6B4F" stroke-width="2" marker-end="url(#cg)"/>
# MAGIC <line x1="555" y1="110" x2="600" y2="110" stroke="#B23A20" stroke-width="2" marker-end="url(#cr)"/>
# MAGIC <rect x="605" y="8" width="150" height="48" rx="8" fill="#fff" stroke="#2E6B4F"/>
# MAGIC <text x="680.0" y="29" text-anchor="middle" font-size="14" font-weight="700" fill="#2E6B4F">+16.7 % Monterrey</text>
# MAGIC <text x="680.0" y="45" text-anchor="middle" font-size="12" fill="#2E6B4F">pico encontrado</text>
# MAGIC <rect x="605" y="86" width="150" height="48" rx="8" fill="#fff" stroke="#B23A20"/>
# MAGIC <text x="680.0" y="107" text-anchor="middle" font-size="14" font-weight="700" fill="#B23A20">0 filas</text>
# MAGIC <text x="680.0" y="123" text-anchor="middle" font-size="12" fill="#B23A20">«no hay anomalías»</text>
# MAGIC </svg>
# MAGIC
# MAGIC <div style="border-left:4px solid #ff9800;background:#fff3e0;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#ef6c00;">ATENCIÓN · lo corre el instructor:</b> este experimento modifica la función <b>compartida</b> <code>detect_churn_anomalies</code>
# MAGIC mientras dura la celda. Al final la restaura con los COMMENTs originales de <code>02_tools.sql</code> (y vuelve a aplicar los grants del agente,
# MAGIC porque <code>CREATE OR REPLACE</code> los borra). Si la celda falla a la mitad, el bloque <code>finally</code> la restaura igual.</div>

# COMMAND ----------

QUESTION = "¿Subieron las bajas de clientes en Monterrey la última semana?"
DETECT = f"{CATALOG}.agent_tools.detect_churn_anomalies"

def first_calls(tool):
    """Run a one-tool agent and return the arguments the model chose, plus its final answer."""
    g = build_graph(llm, [tool], "Eres Churn Watcher de BancoBricks. Los datos terminan el 2026-12-07. Usa la herramienta para responder.")
    out = g.invoke({"messages": [("user", QUESTION)]}, {"recursion_limit": 10})
    calls = [c["args"] for m in out["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    return calls, course.final_text(out["messages"])

good_calls, good_answer = first_calls(next(t for t in uc_tools if t.name.endswith("detect_churn_anomalies")))
print("COMMENT real  →", good_calls, "\n", good_answer[:400], "\n")

# COMMAND ----------

# Build the degraded DDL from the SAME statement in 02_tools.sql: every COMMENT (function and parameters) becomes vague.
# COMMENT ON FUNCTION is not supported on SQL warehouses, so the function is re-created (CREATE OR REPLACE).
import re
_stmts = course.split_statements((course.INCLUDES / "sql" / "02_tools.sql").read_text())
detect_ddl = _stmts[0].replace("{catalog}", CATALOG)
assert "COMMENT 'Use FIRST to find" in detect_ddl, "unexpected 02_tools.sql layout"
head, tail = detect_ddl.split("\nRETURNS TABLE", 1)
head = re.sub(r"COMMENT '[^']*'", "COMMENT 'Input value.'", head)          # parámetros: COMMENT vago
tail = re.sub(r"\nCOMMENT '.*?'\nRETURN", "\nCOMMENT 'Runs a query.'\nRETURN", tail, count=1, flags=re.S)  # función: COMMENT vago
vague_ddl = head + "\nRETURNS TABLE" + tail

try:
    spark.sql(vague_ddl)                                           # función con un COMMENT vago
    vague_tool = UCFunctionToolkit(function_names=[DETECT]).tools[0]
    bad_calls, bad_answer = first_calls(vague_tool)
    print("COMMENT vago  →", bad_calls, "\n", bad_answer[:400], "\n")
finally:
    course.run_sql_file(spark, "02_tools.sql", CATALOG)            # restaura las 4 funciones con sus COMMENTs originales
    _principals = [p.strip() for p in (cfg.get("agent_principals") or "").split(",") if p.strip()]
    _grants = (course.INCLUDES / "sql" / "04_agent_grants.sql").read_text()
    for p in _principals:                                          # CREATE OR REPLACE borra los grants: se vuelven a aplicar
        for stmt in course.split_statements(_grants):
            spark.sql(stmt.replace("{catalog}", CATALOG).replace("{principal}", p))
    print("restaurado: COMMENT original en las 4 funciones; grants reaplicados a", len(_principals), "principal(es)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Discútelo.** Con los COMMENTs reales, el modelo traduce *bajas de clientes* a `kpi='account_closures'` (la lista está en el COMMENT del
# MAGIC parámetro), usa `grain='week'` (el COMMENT dice que es semana contra semana) y encuentra el pico de Monterrey (+16.7 %).
# MAGIC Con los COMMENTs vagos **inventa** los valores: `kpi='churn'` y `grain='daily'` / `'weekly'`, que no existen. La función devuelve cero filas,
# MAGIC y el agente concluye *"no se detectaron anomalías"*, una respuesta segura y falsa. **Mismo código, peor agente:** la documentación
# MAGIC de las herramientas es trabajo de producto, y el contrato de los valores permitidos es lo que más importa.
# MAGIC <div style="border-left:4px solid #4caf50;background:#e8f5e9;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#2e7d32;">TIP:</b> en UC la descripción vive en los <code>COMMENT</code> de la función y de cada parámetro. Versiónalos en Git junto con el DDL
# MAGIC (aquí, <code>notebooks/Includes/sql/02_tools.sql</code>) y pruébalos con un experimento como este antes de cada cambio.</div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## C · SQL sobre Metric Views y Genie como herramienta
# MAGIC
# MAGIC El agente nunca lee tablas `silver`. Sus preguntas libres pasan por la **capa semántica gobernada**: las Metric Views
# MAGIC `mv_retention_kpis` y `mv_churn_risk`, a través de un **espacio de Genie**.
# MAGIC
# MAGIC ### C1. La Metric View (lo que ve Genie)

# COMMAND ----------

display(spark.sql(f"""
SELECT event_week, segment, CAST(MEASURE(account_closures) AS BIGINT) AS cierres, ROUND(MEASURE(closure_rate_bps), 1) AS cierres_por_10k_bps
FROM {CATALOG}.bb_gold.mv_retention_kpis
WHERE event_date BETWEEN DATE'2026-11-24' AND DATE'2026-12-07' AND region = 'Monterrey'
GROUP BY ALL ORDER BY event_week, segment"""))

# COMMAND ----------

# MAGIC %md ### C2. Espacio de Genie como herramienta (SDK), creado por API en el setup

# COMMAND ----------

from churn_watcher_core.tools import genie_tool
ask_genie = genie_tool(settings, w)
print(ask_genie.description[:200], "...\n")
ans = json.loads(ask_genie.invoke({"question": "Cierres de cuenta por segmento en Monterrey del 2026-12-01 al 2026-12-07"}))
print("SQL generado por Genie:\n", ans["sql"])
print("\ncolumnas:", ans["columns"]); [print(r) for r in (ans["rows"] or [])[:8]]

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### C3. Servidores MCP administrados
# MAGIC
# MAGIC **MCP** (Model Context Protocol) es el estándar abierto para exponer herramientas a los agentes. Databricks hospeda **servidores MCP
# MAGIC administrados** para tus activos gobernados: no hay servidor que operar y los permisos de Unity Catalog se aplican en cada llamada:
# MAGIC
# MAGIC | Servidor MCP administrado | URL | Herramientas que expone |
# MAGIC |---|---|---|
# MAGIC | Funciones UC | `/api/2.0/mcp/functions/{catalog}/{schema}` | cada función del esquema (nuestras 4 funciones) |
# MAGIC | Espacio de Genie | `/api/2.0/mcp/genie/{space_id}` | consultas en lenguaje natural sobre el espacio |
# MAGIC | Vector Search | `/api/2.0/mcp/vector-search/{catalog}/{schema}` | cada índice del esquema |
# MAGIC | **Externos** (Confluence, Slack, Jira, Glean…) | conexión UC + proxy MCP de Databricks / marketplace | credenciales guardadas una vez en una conexión UC, gobernadas con `USE CONNECTION` |
# MAGIC
# MAGIC Son las mismas herramientas de las secciones B y C2, pero el agente las **descubre en tiempo de ejecución**: si agregas una función
# MAGIC al esquema, el agente la recibe sin redesplegar.

# COMMAND ----------

import asyncio, nest_asyncio
nest_asyncio.apply()
from churn_watcher_core.tools import mcp_tools

try:
    mcp = asyncio.get_event_loop().run_until_complete(mcp_tools(settings, w))
    for t in mcp:
        print(f"MCP tool: {t.name:<45} {t.description[:90]}")
    MCP_ENABLED = True
except Exception as e:
    MCP_ENABLED = False
    print("MCP administrado no disponible en este workspace todavía:", str(e)[:300])
    print("→ Admin: Settings › Previews › 'Managed MCP Servers'. El agente cae a UCFunctionToolkit + Genie por SDK (mismas herramientas).")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">NOTA · MCP externo para lectura:</b> para *leer* (por ejemplo, el runbook de retención en Confluence, o el canal de un incidente
# MAGIC en Slack) los servidores MCP externos son la herramienta correcta. Para <b>escribir en Slack</b>, Churn Watcher <b>no</b> recibe una herramienta
# MAGIC MCP de Slack: solo puede proponer un borrador (bloque 4), y un job publicador envía los borradores aprobados (bloque 7).
# MAGIC Genie también tiene un conector nativo de Slack que soporta la misma idea ("publica solo resúmenes").</div>

# COMMAND ----------

# MAGIC %md
# MAGIC ## D · Vector Search: el conocimiento que los números no tienen
# MAGIC Las definiciones ("una cuenta cerrada = baja confirmada por el cliente"), el **runbook** ("el fin de semana de compras de noviembre es
# MAGIC esperado: no alertes"), la **matriz de severidad**, los **dueños** a etiquetar y el **formato de Slack** viven en
# MAGIC `bb_gold.knowledge_docs` (en español), indexados con embeddings administrados en `bb_gold.knowledge_index`.
# MAGIC
# MAGIC ### D1. Herramienta de recuperación nativa de LangChain

# COMMAND ----------

from databricks_langchain import VectorSearchRetrieverTool
vs_tool = VectorSearchRetrieverTool(index_name=settings.knowledge_index, tool_name="search_bank_knowledge",
                                    tool_description="Busca definiciones de KPIs de retención de BancoBricks, el runbook de alertas, los dueños y el formato de Slack.",
                                    num_results=2, columns=["doc_id", "title", "content"])
hits = vs_tool.invoke("¿Debemos alertar si suben las transferencias salientes durante el fin de semana largo de compras?")   # la salida es texto para el LLM
print(str(hits)[:900])

# COMMAND ----------

# MAGIC %md
# MAGIC ### D2. La versión del núcleo
# MAGIC `churn_watcher_core` envuelve la llamada `query_index` del SDK, así que la misma herramienta funciona con cualquier autenticación (OAuth
# MAGIC en tu laptop, passthrough en Model Serving, el service principal de la App) y **se degrada con elegancia** si el índice no está disponible.

# COMMAND ----------

from churn_watcher_core.tools import knowledge_tool
print(knowledge_tool(settings, w).invoke({"query": "¿qué oferta de retención aplica si el cliente se va por comisiones?"})[:700])

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## E · La caja de herramientas completa en acción
# MAGIC Ahora la caja de herramientas de producción (funciones UC + Vector Search + Genie + la herramienta de borradores) sobre una pregunta abierta.
# MAGIC Fíjate en qué herramientas elige y en qué orden; la alerta **no** se publica porque nadie la pidió.

# COMMAND ----------

from churn_watcher_core import build_tools
tools = build_tools(settings, w)
watcher = build_graph(llm, tools, PROMPT)
out = watcher.invoke({"messages": [("user", "Revisa cierres, cancelaciones, quejas y transferencias de los últimos 7 días. ¿Hay algo que debamos comunicarle al negocio?")]},
                     {"recursion_limit": 30})
course.print_run(out["messages"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## F · Conclusión
# MAGIC - Las **funciones UC** son herramientas deterministas y gobernadas; el **COMMENT es la API** que lee el LLM.
# MAGIC - El agente llega a los datos a través de la **capa semántica** (Metric Views / Genie), nunca a las tablas silver ni a la PII.
# MAGIC - `get_at_risk_customers` convierte un **modelo de ML** en una herramienta: el agente recibe scores y ofertas, nunca features ni nombres.
# MAGIC - **Vector Search** trae el runbook y las definiciones: el "criterio" del agente está anclado en las reglas de BancoBricks.
# MAGIC - **MCP administrado** convierte esquemas y espacios de Genie en servidores de herramientas descubribles; MCP externo agrega *lecturas* de Confluence/Slack.
# MAGIC
# MAGIC **Siguiente → 04 · Seguridad, acceso y human in the loop.**

# COMMAND ----------

# MAGIC %md
# MAGIC &copy; 2026 Databricks, Inc. All rights reserved. Apache, Apache Spark, Spark, the Spark Logo, Apache Iceberg, Iceberg, and the Apache Iceberg logo are trademarks of the <a href="https://www.apache.org/" target="_blank">Apache Software Foundation</a>.<br/>
# MAGIC <a href="https://databricks.com/privacy-policy" target="_blank">Privacy Policy</a> | <a href="https://databricks.com/terms-of-use" target="_blank">Terms of Use</a> | <a href="https://help.databricks.com/" target="_blank">Support</a>
