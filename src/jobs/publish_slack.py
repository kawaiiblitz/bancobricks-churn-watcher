# Databricks notebook source
# MAGIC %md
# MAGIC # Churn Watcher · tarea diaria 2 — publicar en Slack los borradores aprobados
# MAGIC Publica solo las filas con `status = 'APPROVED'` a través de la conexión HTTP de UC. En modo `shadow` nunca se aprueba nada,
# MAGIC así que esta tarea no hace nada. Si el secreto del webhook no está configurado, en su lugar renderiza los mensajes (dry run).

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0 langgraph==1.2.22 databricks-langchain==0.21.0 databricks-sdk==0.170.0
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "bancobricks_agents")
dbutils.widgets.text("slack_connection", "slack_bancobricks")
import os, sys, json
sys.path.insert(0, os.path.abspath(".."))              # bundle layout: files/src/jobs/<this> -> files/src
from churn_watcher_core.publisher import connection_exists, ensure_connection, publish_approved, secret_available

CATALOG = dbutils.widgets.get("catalog")
CONN = dbutils.widgets.get("slack_connection")
DRAFTS = f"{CATALOG}.agent_tools.alert_drafts"

live = secret_available(dbutils)
if live and not connection_exists(spark, CONN):
    ensure_connection(spark, CONN)
results = publish_approved(spark, DRAFTS, CONN, dry_run=not live)
print(("LIVE" if live else "DRY RUN (no webhook secret)"), f"- {len(results)} approved drafts")
for r in results:
    print(json.dumps({k: v for k, v in r.items() if k != "payload"}))
    if r["status"] == "DRY_RUN":
        blocks = r["payload"]["blocks"]
        displayHTML(f"<div style='border:1px solid #ddd;border-radius:8px;padding:10px;max-width:720px;font-family:Lato,sans-serif'>"
                    f"<b>{blocks[0]['text']['text']}</b><br>{blocks[1]['text']['text'].replace(chr(10), '<br>')}</div>")
