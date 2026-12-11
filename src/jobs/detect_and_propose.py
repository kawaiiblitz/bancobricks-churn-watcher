# Databricks notebook source
# MAGIC %md
# MAGIC # Churn Watcher · tarea diaria 1 — detectar y proponer
# MAGIC Carga el agente **registrado** (`models:/<catalog>.agents.churn_watcher@champion`) y le pide el escaneo diario.
# MAGIC Cada hallazgo se convierte en una fila de `alert_drafts`; el estatus depende del `rollout_mode`, que controla el operador:
# MAGIC `shadow` → SHADOW (nunca se publica) · `gated` → PROPOSED (una persona aprueba) · `auto` → APPROVED para severidad baja.

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0 langgraph==1.2.22 databricks-langchain==0.21.0 databricks-agents==1.13.0 databricks-sdk==0.170.0
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "bancobricks_agents")
dbutils.widgets.dropdown("rollout_mode", "shadow", ["shadow", "gated", "auto"])
dbutils.widgets.text("model_alias", "champion")
import os, sys, json
CATALOG = dbutils.widgets.get("catalog")
MODE = dbutils.widgets.get("rollout_mode")
cfg = {r.key: r.value for r in spark.sql(f"SELECT key, value FROM {CATALOG}.agent_tools.course_config").collect()}
os.environ.update({"CHURN_WATCHER_CATALOG": CATALOG, "CHURN_WATCHER_WAREHOUSE_ID": cfg["warehouse_id"],
                   "CHURN_WATCHER_GENIE_SPACE_ID": cfg["genie_space_id"], "CHURN_WATCHER_VS_INDEX": cfg["vs_index"],
                   "CHURN_WATCHER_ALLOW_ROLLOUT_OVERRIDE": "true",          # trusted caller: this job
                   "CHURN_WATCHER_AGENT_VERSION": f"job@{dbutils.widgets.get('model_alias')}"})
dbutils.widgets.text("run_id", "manual")             # the job passes {{job.run_id}}
run_id = dbutils.widgets.get("run_id")

import mlflow
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(cfg["experiment"])
model_uri = f"models:/{cfg['uc_model']}@{dbutils.widgets.get('model_alias')}"
try:
    agent = mlflow.pyfunc.load_model(model_uri)
    print("loaded", model_uri)
except Exception as e:
    # Before notebook 07 registers the model: fall back to the repo code (same core)
    print(f"registered model not available ({str(e)[:120]}) -> using repo code")
    sys.path.insert(0, os.path.abspath(".."))          # bundle layout: files/src/jobs/<this> -> files/src
    from agent import AGENT as agent

# COMMAND ----------

TASK = ("Revisión diaria de retención. Revisa account_closures, card_cancellations, complaints y transfers_out_mxn a nivel day "
        "y account_closures y card_cancellations a nivel week, para los últimos 14 días. Para cada hallazgo que NO sea estacionalidad "
        "esperada, dimensiona a los clientes en riesgo y propone una alerta con propose_retention_alert. "
        "Al final da un resumen corto de lo que propusiste y de lo que solo anotaste.")
request = {"input": [{"role": "user", "content": TASK}], "custom_inputs": {"rollout_mode": MODE, "run_id": f"job-{run_id}"}}
response = agent.predict(request)
items = response["output"] if isinstance(response, dict) else [i.model_dump() if hasattr(i, "model_dump") else i for i in response.output]
final = [i for i in items if i.get("type") == "message"]
print(final[-1]["content"][0]["text"] if final else items[-1])

# COMMAND ----------

display(spark.sql(f"""SELECT alert_key, severity, status, rollout_mode, title, created_at FROM {CATALOG}.agent_tools.alert_drafts
                      ORDER BY created_at DESC LIMIT 20"""))
