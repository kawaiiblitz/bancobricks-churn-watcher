# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:22px 26px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC   <div style="font-size:12px;letter-spacing:2px;opacity:.85;">BANCOBRICKS × DATABRICKS · TALLER DE AGENTES · BLOQUE 7 DE 7 · 18 MIN</div>
# MAGIC   <div style="font-size:28px;font-weight:800;margin-top:6px;">Demo · Despliegue, Slack y producción</div>
# MAGIC   <div style="font-size:15px;opacity:.92;margin-top:6px;"><code style="background:rgba(255,255,255,.18);color:#fff;border:none;">agents.deploy()</code>, Asset Bundles, Slack con aprobación humana, CI/CD y las dos formas de usar el agente</div>
# MAGIC </div>
# MAGIC
# MAGIC ## Objetivos de aprendizaje
# MAGIC 1. Ver el agente desplegado y llamarlo como una **API**.
# MAGIC 2. Correr el ciclo del **job** diario: el agente propone, una persona aprueba y el publicador publica en **Slack**.
# MAGIC 3. Saber cómo llegan los cambios a producción (**CI/CD**, dev → prod).
# MAGIC 4. Comparar las dos formas de usar el agente: **endpoint (API)** vs **Agent Bricks App (chat)**.
# MAGIC
# MAGIC <div style="border-left:4px solid #ff9800;background:#fff3e0;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#ef6c00;">INSTRUCTOR:</b> se puede correr de arriba a abajo: aquí no se despliega ni se registra nada (eso ya se hizo antes, ≈15 min).
# MAGIC Diez minutos antes de la sesión corre la sección B una vez para despertar el endpoint. La sección E1 vacía <code>alert_drafts</code>; la E2 publica en Slack si el secreto ya existe.</div>

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0 langgraph==1.2.22 databricks-langchain==0.21.0 databricks-agents==1.13.0 databricks-sdk==0.170.0
# MAGIC %restart_python

# COMMAND ----------

# SETUP: carga la configuración del curso y se conecta al workspace. Aquí no se despliega ni se cambia nada.
import os, sys, json, time
sys.path.insert(0, os.path.abspath("./Includes"))
import course
cfg = course.setup(spark, dbutils)
CATALOG = cfg["catalog"]
import mlflow
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(cfg["experiment"])
from databricks.sdk import WorkspaceClient
w = WorkspaceClient()
from churn_watcher_core import Settings
settings = Settings()
UC_MODEL, ENDPOINT = cfg["uc_model"], cfg["serving_endpoint"]   # el paquete en UC y el nombre del endpoint
print(UC_MODEL, "→", ENDPOINT)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## A · El agente, desplegado como endpoint (ya está hecho, no se corre en vivo)
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">¿Por qué desplegar?</b> Hasta ahora el agente solo corría <b>dentro de nuestro notebook</b>: cuando se cierra el notebook, el agente desaparece.
# MAGIC Para usarlo desde otros sistemas, Databricks tiene que mantenerlo corriendo en un servidor con su propia dirección web. Eso es un <b>endpoint de Model Serving</b>:
# MAGIC nuestro agente, siempre disponible en una URL (<code>/serving-endpoints/churn-watcher/invocations</code>). Un programa manda una pregunta a esa URL y recibe la respuesta.<br><br>
# MAGIC <b style="color:#1565c0;">Cómo se creó</b> (ayer, porque tarda ≈15 min):
# MAGIC <ol style="margin:6px 0 0 0;">
# MAGIC <li><b>Empaquetar</b> el código del agente (<code>src/agent.py</code> + las herramientas) como un modelo.</li>
# MAGIC <li><b>Registrar</b> el paquete en Unity Catalog: <code>bancobricks_agents.agents.churn_watcher</code>, con la versión buena marcada <code>@champion</code>.</li>
# MAGIC <li><b>Desplegarlo</b> con una sola llamada, <code>agents.deploy()</code>. Databricks lo pone en un servidor: el endpoint <code>churn-watcher</code>.</li>
# MAGIC </ol></div>
# MAGIC
# MAGIC **El código de los 3 pasos** (se muestra, no se corre; la versión completa está en el repo):
# MAGIC ```python
# MAGIC # 1 · EMPAQUETAR: guarda el código del agente + los recursos que puede usar + las librerías fijas, como un solo modelo
# MAGIC with mlflow.start_run():
# MAGIC     info = mlflow.pyfunc.log_model(
# MAGIC         name="churn_watcher",
# MAGIC         python_model="src/agent.py",                    # el agente
# MAGIC         code_paths=["src/churn_watcher_core"],          # sus herramientas, prompts y grafo
# MAGIC         resources=[...],                                # funciones UC, tablas, endpoint del modelo que puede usar
# MAGIC         pip_requirements=["mlflow==3.18.0", "langgraph==1.2.22", ...])
# MAGIC
# MAGIC # 2 · REGISTRAR: guarda el paquete en Unity Catalog como versión nueva y márcala como la buena
# MAGIC mv = mlflow.register_model(info.model_uri, "bancobricks_agents.agents.churn_watcher")
# MAGIC MlflowClient().set_registered_model_alias("bancobricks_agents.agents.churn_watcher", "champion", mv.version)
# MAGIC
# MAGIC # 3 · DESPLEGAR: pon esa versión en un servidor con su propia URL (≈15 min la primera vez)
# MAGIC agents.deploy("bancobricks_agents.agents.churn_watcher", mv.version, endpoint_name="churn-watcher", scale_to_zero=True)
# MAGIC ```

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #FF3621;background:#FFF1EE;padding:10px 16px;border-radius:4px;margin:8px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#B5250F;">CONSOLA · el paquete, y luego el endpoint</b>
# MAGIC <ol style="margin:6px 0 0 0;">
# MAGIC <li>Abre el paquete: <b>Catalog</b> › <code>bancobricks_agents</code> › <code>agents</code> › <b>Models</b> › <code>churn_watcher</code>.
# MAGIC Muestra las <b>versiones</b> (cada una = el código del agente + los recursos que puede usar + las librerías fijas) y el alias <code>@champion</code> = "esta es la versión buena".</li>
# MAGIC <li>El flujo: código en <code>src/</code> → paquete <code>churn_watcher@champion</code> → lo usan el <b>endpoint</b> y el <b>job diario</b>.</li>
# MAGIC <li>Menú izquierdo › <b>Serving</b> › clic en <code>churn-watcher</code>.</li>
# MAGIC <li>Muestra el estado <b>Ready</b> y la versión servida (el modelo <code>@champion</code> de Unity Catalog).</li>
# MAGIC <li>Muestra <b>Scale to zero</b>: cuando nadie lo llama, casi no cuesta.</li>
# MAGIC </ol>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md ### B · Llamar a la API del agente
# MAGIC Cualquier programa puede mandar una pregunta a la URL del endpoint y recibir la respuesta. Aquí lo llamamos desde el notebook.

# COMMAND ----------

# El endpoint escala a cero cuando nadie lo usa: la primera llamada puede tardar 1-3 min en despertarlo, más ≈40 s de trabajo del agente.
# Por eso damos 5 minutos de timeout (el default del SDK es 60 s). Córrela una vez antes de la sesión para calentarlo.
import requests
t0 = time.time()
r = requests.post(f"{w.config.host}/serving-endpoints/{ENDPOINT}/invocations", headers=w.config.authenticate(), timeout=300,
                  json={"input": [{"role": "user", "content": "¿Por qué se dispararon las quejas el 25 de noviembre? Tres líneas."}]})
r.raise_for_status()
resp = r.json()
# La respuesta es una lista: las llamadas a herramientas que hizo el agente y luego su mensaje final.
msgs = [o for o in resp["output"] if o["type"] == "message"]
print(f"{time.time() - t0:.1f}s ·", [o.get("name", "").split("__")[-1] for o in resp["output"] if o["type"] == "function_call"])
print(msgs[-1]["content"][0]["text"] if msgs else resp)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">Cómo leer la salida de arriba:</b> la primera línea = cuántos segundos tardó y las herramientas que usó el agente
# MAGIC (por ejemplo <code>detect_churn_anomalies</code>, <code>decompose_churn_change</code>, <code>get_business_context</code>). Después, la respuesta: el pico de quejas del 25 de noviembre y su causa probable.
# MAGIC Es el mismo agente de los bloques 4 a 6, ahora respondiendo desde el endpoint. Si la primera llamada es lenta, el endpoint estaba despertando (scale to zero).
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #FF3621;background:#FFF1EE;padding:10px 16px;border-radius:4px;margin:8px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#B5250F;">CONSOLA · la traza de la llamada que acabas de hacer</b>
# MAGIC <ol style="margin:6px 0 0 0;">
# MAGIC <li>Menú izquierdo › <b>Experiments</b> › el experimento del curso › <b>Traces</b>.</li>
# MAGIC <li>La fila de arriba es la pregunta sobre las quejas. Ábrela: los mismos turnos y herramientas que en el bloque 5, pero esta vez corrió en el endpoint.</li>
# MAGIC </ol>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## E · Job de producción con Asset Bundles
# MAGIC El repo **es** el despliegue: `databricks.yml` y `resources/churn_watcher_daily.job.yml` definen el job diario
# MAGIC (`detect_and_propose` → `publish_slack`), con `rollout_mode` como **parámetro del job**.
# MAGIC ```bash
# MAGIC databricks bundle deploy -t dev                                   # o -t shared
# MAGIC databricks bundle run churn_watcher_daily -t dev --params rollout_mode=shadow
# MAGIC ```

# COMMAND ----------

# Imprime la definición del job (un archivo YAML). Este archivo ES el job: desplegar el bundle lo crea en el workspace.
job_yml = os.path.join(course.REPO, "resources", "churn_watcher_daily.job.yml")
print(open(job_yml).read() if os.path.exists(job_yml) else "(el bundle no está en esta carpeta: ver resources/churn_watcher_daily.job.yml en el repo)")
# Busca el job en el workspace (puede no estar desplegado todavía).
try:
    job = next(iter(w.jobs.list(name="[Churn Watcher] daily watch")), None) or \
          next((j for j in w.jobs.list() if j.settings and j.settings.name.endswith("[Churn Watcher] daily watch")), None)
    print("job del bundle:", job.job_id if job else "todavía no desplegado (corre `databricks bundle deploy`)")
except Exception as e:
    print("no se pudo listar jobs:", str(e)[:120])

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #FF3621;background:#FFF1EE;padding:10px 16px;border-radius:4px;margin:8px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#B5250F;">CONSOLA · el job diario</b>
# MAGIC <ol style="margin:6px 0 0 0;">
# MAGIC <li>Menú izquierdo › <b>Jobs & Pipelines</b> › <code>[Churn Watcher] daily watch</code>.</li>
# MAGIC <li>Muestra las 2 tareas: <code>detect_and_propose</code> → <code>publish_slack</code>.</li>
# MAGIC <li>Muestra el horario: todos los días a las 13:00 UTC (07:00 en Ciudad de México) y el parámetro <code>rollout_mode</code> = <code>shadow</code>. Está pausado durante el taller.</li>
# MAGIC </ol>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md ### E1. Correr un ciclo diario en modo **gated** (en línea, mismo código que la tarea del job)

# COMMAND ----------

# UN CICLO DIARIO, corrido a mano (es lo que hace el job a las 07:00).
# Ojo: esta primera línea vacía alert_drafts para que solo veas las propuestas de hoy.
spark.sql(f"DELETE FROM {settings.drafts_table}")
os.environ["CHURN_WATCHER_ALLOW_ROLLOUT_OVERRIDE"] = "true"        # esta notebook actúa como el job (llamador confiable)
# Carga el paquete marcado @champion desde Unity Catalog (el mismo que usa el job)
champion = mlflow.pyfunc.load_model(f"models:/{UC_MODEL}@champion")
# La instrucción que el job le da al agente cada mañana (src/jobs/detect_and_propose.py)
TASK = ("Revisión diaria de retención. Revisa account_closures, card_cancellations, complaints y transfers_out_mxn a nivel day "
        "y account_closures y card_cancellations a nivel week, para los últimos 14 días. Para cada hallazgo que NO sea estacionalidad "
        "esperada, dimensiona a los clientes en riesgo y propone una alerta con propose_retention_alert. "
        "Al final da un resumen corto de lo que propusiste y de lo que solo anotaste.")
# Corre el agente en modo "gated": puede guardar propuestas, pero una persona debe aprobar cada una antes de llegar a Slack
out = champion.predict({"input": [{"role": "user", "content": TASK}],
                        "custom_inputs": {"rollout_mode": "gated", "run_id": "nb07-demo"}})
msgs = [m for m in out["output"] if m["type"] == "message"]
print(msgs[-1]["content"][0]["text"][:1500] if msgs else f"(sin mensaje final; {len(out['output'])} items: el agente solo llamó herramientas)")
# Lo que el agente guardó en alert_drafts: una fila por alerta propuesta, estatus PROPOSED
display(spark.sql(f"SELECT alert_key, severity, status, title FROM {settings.drafts_table} ORDER BY severity"))

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">Cómo leer el resultado:</b> primero, el resumen del agente (qué propuso y qué solo anotó, por ejemplo el fin de semana largo de noviembre).
# MAGIC Después la tabla: <b>una fila por alerta propuesta</b>, todas con estatus <code>PROPOSED</code>. Esperamos cuatro borradores: cierres de Monterrey en nómina
# MAGIC (semana del 1 de diciembre), quejas de la app (25 de noviembre), cierres de jóvenes en CDMX (26-28 de noviembre) y cancelaciones de tarjetas premium (semana del 24).
# MAGIC **No** debe haber borrador para las transferencias del fin de semana largo: es estacionalidad esperada. Nada ha llegado a Slack todavía.
# MAGIC </div>

# COMMAND ----------

# MAGIC %md ### E2. Aprobación humana y después el publicador envía a Slack

# COMMAND ----------

# APROBACIÓN HUMANA. En la vida real una persona da clic en Aprobar en Slack (bloque 4). Aquí, para ahorrar tiempo, aprobamos severidad alta y media con SQL.
# Una alerta de severidad baja se quedaría en PROPOSED: nadie la aprobó, así que no se publica.
spark.sql(f"""UPDATE {settings.drafts_table} SET status = 'APPROVED', reviewed_by = current_user(), reviewed_at = current_timestamp()
              WHERE status = 'PROPOSED' AND severity IN ('high', 'medium')""")
# publish_approved vive en src/churn_watcher_core/publisher.py (un .py, no una notebook). Por dentro hace:
#   SELECT alert_key, title, body, severity FROM alert_drafts WHERE status = 'APPROVED' AND posted_at IS NULL
# y publica cada fila (título + cuerpo + severidad) a través de la conexión HTTP de UC, y marca la fila como POSTED.
from churn_watcher_core.publisher import connection_exists, ensure_connection, publish_approved, secret_available
CONN = cfg.get("slack_connection", "slack_bancobricks")
# Revisa que el secreto del webhook exista; si no, solo muestra una vista previa (DRY RUN) en lugar de publicar.
live = secret_available(dbutils)
if live and not connection_exists(spark, CONN):
    ensure_connection(spark, CONN)
print("Slack:", f"EN VIVO vía la conexión {CONN}" if live else
      f"DRY RUN (secreto {cfg.get('secret_scope', 'bancobricks_agents')}/slack_webhook_url no configurado)")

# EL PUBLICADOR: publica cada fila APPROVED en Slack y la marca como POSTED
for r in publish_approved(spark, settings.drafts_table, CONN, dry_run=not live):
    print(r["alert_key"], "→", r["status"])
    if r["status"] == "DRY_RUN":
        b = r["payload"]["blocks"]
        displayHTML(course.slack_preview(b[0]["text"]["text"], b[1]["text"]["text"]))
display(spark.sql(f"SELECT alert_key, severity, status, reviewed_by, posted_at FROM {settings.drafts_table}"))

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border:2px solid #4A154B;background:#F8F0F8;padding:12px 16px;border-radius:6px;margin:8px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <div style="font-size:16px;font-weight:800;color:#4A154B;letter-spacing:.5px;">&#8599; SI EL SECRETO EXISTE, REVISA SLACK · #retencion-alertas</div>
# MAGIC <div style="margin-top:6px;"><b>Deberías ver:</b> las historias aprobadas (severidad alta y media), un mensaje por cada una.<br>Salieron solo porque una persona las aprobó.
# MAGIC Si no hay secreto, la celda anterior mostró las tarjetas en modo DRY RUN: es el mismo mensaje que llegaría a Slack.<br>
# MAGIC Vuelve a correr la celda: no se publica nada nuevo (es idempotente), porque las filas ya tienen <code>posted_at</code>.</div></div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## E3 · Del bundle a CI/CD
# MAGIC
# MAGIC El bundle **es** el despliegue y la evaluación del bloque 6 **es** la prueba. CI/CD solo las conecta, para que ningún cambio de prompt,
# MAGIC herramienta o modelo llegue al workspace de BancoBricks sin pasar los números.
# MAGIC
# MAGIC <svg viewBox="0 0 860 150" width="100%" style="max-width:860px;font-family:system-ui,sans-serif" xmlns="http://www.w3.org/2000/svg">
# MAGIC <defs><marker id="cc" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#1B3139"/></marker></defs>
# MAGIC <rect x="5" y="5" width="850" height="140" rx="10" fill="#F5F8FA" stroke="#1B3139" stroke-width="1.5"/>
# MAGIC <rect x="20" y="50" width="120" height="56" rx="6" fill="#1B3139"/><text x="80" y="75" font-size="13" fill="#fff" text-anchor="middle" font-weight="700">Pull request</text><text x="80" y="40" font-size="11" text-anchor="middle" fill="#5A6B75">Azure Repos</text><text x="80" y="93" font-size="11" fill="#fff" text-anchor="middle">prompt, herramienta, modelo</text>
# MAGIC <rect x="175" y="50" width="150" height="56" rx="6" fill="#fff" stroke="#1B3139"/><text x="250" y="75" font-size="13" text-anchor="middle" font-weight="700">1 · Revisiones</text><text x="250" y="93" font-size="11" text-anchor="middle" fill="#5A6B75">pytest + bundle validate</text>
# MAGIC <rect x="360" y="50" width="150" height="56" rx="6" fill="#FF3621"/><text x="435" y="75" font-size="13" fill="#fff" text-anchor="middle" font-weight="700">2 · Compuerta de evaluación</text><text x="435" y="93" font-size="11" fill="#fff" text-anchor="middle">bloque 6, rápida, ≥ 0.9</text>
# MAGIC <rect x="545" y="50" width="130" height="56" rx="6" fill="#fff" stroke="#1B3139"/><text x="610" y="75" font-size="13" text-anchor="middle" font-weight="700">Merge a main</text><text x="610" y="93" font-size="11" text-anchor="middle" fill="#5A6B75">revisión de código</text>
# MAGIC <rect x="710" y="50" width="135" height="56" rx="6" fill="#fff" stroke="#1B3139"/><text x="777" y="75" font-size="13" text-anchor="middle" font-weight="700">3 · Desplegar</text><text x="777" y="93" font-size="11" text-anchor="middle" fill="#5A6B75">bundle → shared</text>
# MAGIC <path d="M140 78 L173 78" stroke="#1B3139" marker-end="url(#cc)"/><path d="M325 78 L358 78" stroke="#1B3139" marker-end="url(#cc)"/>
# MAGIC <path d="M510 78 L543 78" stroke="#1B3139" marker-end="url(#cc)"/><path d="M675 78 L708 78" stroke="#1B3139" marker-end="url(#cc)"/>
# MAGIC <text x="435" y="132" font-size="11" text-anchor="middle" fill="#B5250F">la calidad baja → no hay merge</text>
# MAGIC <text x="777" y="132" font-size="11" text-anchor="middle" fill="#5A6B75">se despliega como service principal, arranca en shadow</text>
# MAGIC </svg>
# MAGIC
# MAGIC | Cuándo | Qué corre | Por qué |
# MAGIC |---|---|---|
# MAGIC | cada **pull request** (branch policy en `main`) | `pytest tests/` (contratos de herramientas, núcleo sincronizado) + `databricks bundle validate` | detectar un contrato de herramienta o un bundle roto antes de la revisión |
# MAGIC | un PR que cambia un **prompt, herramienta o modelo** | la evaluación del bloque 6 como job, modo rápido, con umbral (p. ej. `alert_decision` y `must_mention` ≥ 0.9) | la evaluación como pruebas unitarias: si baja la calidad, el PR no hace merge |
# MAGIC | **merge a main** | `databricks bundle deploy -t shared` como service principal de despliegue, con aprobación opcional en el *environment* de Azure DevOps | el pipeline despliega, nunca una laptop; el job arranca en `shadow` |
# MAGIC
# MAGIC **En Azure DevOps** son tres *stages* de un solo `azure-pipelines.yml`: el ejemplo está en `docs/ci/azure_devops_pipeline_example.yml` (no activo).
# MAGIC
# MAGIC | Pieza | Cómo se configura en Azure DevOps |
# MAGIC |---|---|
# MAGIC | **Identidad del pipeline** | *Project settings › Service connections › Azure Resource Manager* con **workload identity federation**: sin secretos que rotar. El service principal de Entra se agrega al workspace de Databricks con sus permisos |
# MAGIC | **Comandos** | cada `databricks bundle ...` corre dentro de un task `AzureCLI@2` (con `useGlobalConfig: true`): la CLI de Databricks usa esa sesión de Azure |
# MAGIC | **Compuerta del PR** | *Repos › Branches › main › Branch policies › Build validation*: el PR no se completa si falla la evaluación |
# MAGIC | **Aprobación antes de producción** | *Pipelines › Environments › bancobricks-shared › Approvals and checks*: una persona aprueba el despliegue, igual que aprueba las alertas |
# MAGIC
# MAGIC Los mismos pasos funcionan en GitHub Actions o GitLab, porque son comandos de la CLI de `databricks`.

# COMMAND ----------

# Imprime el pipeline de Azure DevOps de ejemplo: los 3 pasos del dibujo (revisiones, compuerta de evaluación, despliegue). Es un ejemplo, no está activo.
ci_yml = os.path.join(course.REPO, "docs", "ci", "azure_devops_pipeline_example.yml")
print(open(ci_yml).read() if os.path.exists(ci_yml) else "(el ejemplo de CI/CD está en docs/ci/azure_devops_pipeline_example.yml del repo)")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## E4 · De desarrollo a producción
# MAGIC Todo en este taller corre en **dev**. Producción usa el mismo código, en otro lugar, desplegado por el pipeline.
# MAGIC
# MAGIC | | Dev (este taller) | Producción (BancoBricks) |
# MAGIC |---|---|---|
# MAGIC | Dónde | este workspace, catálogo `bancobricks_agents` | el workspace de producción de BancoBricks, su propio catálogo |
# MAGIC | Quién despliega | nosotros, desde una notebook | el pipeline de CI/CD, como **service principal** (nunca desde una laptop) |
# MAGIC | Paquete del agente | `bancobricks_agents.agents.churn_watcher` | `<catalogo_prod>.agents.churn_watcher` |
# MAGIC | Job diario | **pausado**: no corre solo | corre cada mañana: primeras semanas en `shadow` (propuestas guardadas, nada publicado), luego `gated` (una persona aprueba cada alerta) |
# MAGIC
# MAGIC **1 · Cada ambiente es un target del bundle.** `databricks.yml` ya tiene `dev` y un ejemplo `shared`; producción es un bloque más:
# MAGIC <div style="background:#1E1E1E;border-radius:8px;margin:8px 0 12px 0;max-width:820px;font-family:Menlo,Consolas,monospace;font-size:13px;overflow:hidden"><div style="background:#3A3A3A;padding:6px 10px;"><span style="color:#FF5F56">&#9679;</span> <span style="color:#FFBD2E">&#9679;</span> <span style="color:#27C93F">&#9679;</span><span style="color:#BBB;margin-left:10px;font-family:system-ui,sans-serif;font-size:12px">databricks.yml</span></div><div style="padding:12px 14px;color:#E6E6E6;line-height:1.7;white-space:pre"><span style="color:#6A9955"># databricks.yml · un bloque por ambiente</span>
# MAGIC <span style="color:#9CDCFE">targets</span>:
# MAGIC   <span style="color:#9CDCFE">dev</span>:
# MAGIC     <span style="color:#9CDCFE">mode</span>: <span style="color:#CE9178">development</span>
# MAGIC     <span style="color:#9CDCFE">workspace</span>: {<span style="color:#9CDCFE">host</span>: <span style="color:#CE9178">https://&lt;workspace-dev&gt;.cloud.databricks.com</span>}
# MAGIC   <span style="color:#FFBD2E;font-weight:700">prod</span>:
# MAGIC     <span style="color:#9CDCFE">mode</span>: <span style="color:#CE9178">production</span>
# MAGIC     <span style="color:#9CDCFE">workspace</span>: {<span style="color:#9CDCFE">host</span>: <span style="color:#CE9178">https://&lt;workspace-prod&gt;.cloud.databricks.com</span>}
# MAGIC     <span style="color:#9CDCFE">variables</span>: {<span style="color:#9CDCFE">catalog</span>: <span style="color:#CE9178">&lt;catalogo_prod&gt;</span>}
# MAGIC &nbsp;
# MAGIC <span style="color:#6A9955"># lo despliega el pipeline (como service principal, nunca desde una laptop)</span>
# MAGIC <span style="color:#DCDCAA">databricks bundle deploy</span> -t <span style="color:#FFBD2E;font-weight:700">prod</span></div></div>
# MAGIC Mismo job, mismo código, apuntando al catálogo de producción.
# MAGIC
# MAGIC **2 · Promover el paquete probado, no reconstruirlo.** Copia la versión exacta que pasó la evaluación de dev a prod, y despliega esa:
# MAGIC <div style="background:#1E1E1E;border-radius:8px;margin:8px 0 12px 0;max-width:820px;font-family:Menlo,Consolas,monospace;font-size:13px;overflow:hidden"><div style="background:#3A3A3A;padding:6px 10px;"><span style="color:#FF5F56">&#9679;</span> <span style="color:#FFBD2E">&#9679;</span> <span style="color:#27C93F">&#9679;</span><span style="color:#BBB;margin-left:10px;font-family:system-ui,sans-serif;font-size:12px">Promover a prod · Python</span></div><div style="padding:12px 14px;color:#E6E6E6;line-height:1.7;white-space:pre"><span style="color:#6A9955"># copia la versión exacta que pasó la evaluación, de dev a prod</span>
# MAGIC v = MlflowClient().<span style="color:#DCDCAA">copy_model_version</span>(
# MAGIC         <span style="color:#CE9178">"models:/bancobricks_agents.agents.churn_watcher@champion"</span>,   <span style="color:#6A9955"># de: dev</span>
# MAGIC         <span style="color:#CE9178">"&lt;catalogo_prod&gt;.agents.churn_watcher"</span>)                        <span style="color:#6A9955"># a: prod</span>
# MAGIC &nbsp;
# MAGIC <span style="color:#6A9955"># márcala como la buena en prod, y despliega esa</span>
# MAGIC MlflowClient().<span style="color:#DCDCAA">set_registered_model_alias</span>(<span style="color:#CE9178">"&lt;catalogo_prod&gt;.agents.churn_watcher"</span>, <span style="color:#CE9178">"champion"</span>, v.version)
# MAGIC agents.<span style="color:#DCDCAA">deploy</span>(<span style="color:#CE9178">"&lt;catalogo_prod&gt;.agents.churn_watcher"</span>, v.version, endpoint_name=<span style="color:#CE9178">"churn-watcher"</span>)</div></div>
# MAGIC Así, lo que corre en producción es exactamente lo que se probó en dev, y Unity Catalog registra de dónde vino.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## H · Mismo agente, dos formas de usarlo
# MAGIC
# MAGIC Desplegamos el Churn Watcher **dos veces**. Por dentro es el mismo código: mismas herramientas, mismo prompt. Lo que cambia es **quién hace la pregunta y cómo**.
# MAGIC (El job diario es una tercera forma: carga el mismo modelo `@champion` desde Unity Catalog y lo corre directamente, sección E.)
# MAGIC
# MAGIC **1 · El endpoint `churn-watcher`: para programas**
# MAGIC Otro sistema de BancoBricks (por ejemplo, una herramienta interna o la plataforma de atención) manda una pregunta a una URL con código y recibe la respuesta como texto.
# MAGIC Nadie ve una pantalla. Lo hicimos en la sección B: `POST /serving-endpoints/churn-watcher/invocations`.
# MAGIC
# MAGIC **2 · La App `agent-bricks-churn-watcher`: para personas**
# MAGIC A las 10:00 un analista abre una página web, escribe *"¿Hay algo que alertar la semana pasada?"* y lee la respuesta en un chat.
# MAGIC Al día siguiente, en un chat nuevo, la App **recuerda** lo que el analista le dijo (guardado en Lakebase).
# MAGIC
# MAGIC | | Endpoint `churn-watcher` | App `agent-bricks-churn-watcher` |
# MAGIC |---|---|---|
# MAGIC | Quién pregunta | Un programa (otro sistema) | Una persona |
# MAGIC | Cómo | El código llama a una URL | Escribe en una página de chat |
# MAGIC | Recuerda chats anteriores | No | Sí |
# MAGIC | Corre como (bloque 4) | Su propia identidad (passthrough, o el SP `churn-watcher-sp` en el fallback) | La persona que inició sesión, con sus propios permisos (OBO) |
# MAGIC | Cómo se creó | `agents.deploy()` desde una notebook | `agentbricks deploy` desde una terminal (CLI de Agent Bricks): crea una Databricks App |
# MAGIC
# MAGIC **Un vistazo en el navegador:** abre la app `agent-bricks-churn-watcher` y escribe *"Recuerda: la caída de la app móvil del 25 de noviembre (release 8.4.0) ya es conocida, no la vuelvas a alertar"*.
# MAGIC Luego abre un **chat nuevo** y pregunta *"¿Debemos alertar al negocio por la caída de quejas del 25 de noviembre?"*.
# MAGIC Lo esperado: la primera herramienta es `recall` (busca en su memoria) y la respuesta es **no**, porque es un incidente conocido.
# MAGIC
# MAGIC **Cómo está hecha la app.** Se creó con la **CLI de Agent Bricks**, desde una terminal. La CLI toma nuestro código del agente, le agrega una pantalla de chat y
# MAGIC memoria de largo plazo (Lakebase), y crea una **Databricks App**. El proyecto es la carpeta `churn_watcher_agentbricks/` del repo: `agent/agent.py` es el agente
# MAGIC (mismo `churn_watcher_core` + herramientas de memoria) y `agent.toml` declara la memoria y las trazas.
# MAGIC
# MAGIC <div style="background:#1E1E1E;border-radius:8px;margin:8px 0 12px 0;max-width:760px;font-family:Menlo,Consolas,monospace;font-size:13px;overflow:hidden"><div style="background:#3A3A3A;padding:6px 10px;"><span style="color:#FF5F56">&#9679;</span> <span style="color:#FFBD2E">&#9679;</span> <span style="color:#27C93F">&#9679;</span><span style="color:#BBB;margin-left:10px;font-family:system-ui,sans-serif;font-size:12px">Terminal</span></div><div style="padding:12px 14px;color:#E6E6E6;line-height:1.7;white-space:pre"><span style="color:#6A9955"># 1. una vez: instalar la CLI de Agent Bricks</span>
# MAGIC <span style="color:#DCDCAA">uv tool install databricks-agentbricks</span>
# MAGIC &nbsp;
# MAGIC <span style="color:#6A9955"># 2. crear el proyecto alrededor de nuestro agente existente (agrega la app de chat)</span>
# MAGIC <span style="color:#DCDCAA">agentbricks init --framework langgraph --existing .</span>
# MAGIC &nbsp;
# MAGIC <span style="color:#6A9955"># 3. probarlo en la laptop: abre el chat en http://localhost:8000</span>
# MAGIC <span style="color:#DCDCAA">agentbricks dev</span>
# MAGIC &nbsp;
# MAGIC <span style="color:#6A9955"># 4. activar la memoria de largo plazo, guardada en Lakebase</span>
# MAGIC <span style="color:#DCDCAA">agentbricks memory bind bancobricks-churn-watcher-memory</span>
# MAGIC &nbsp;
# MAGIC <span style="color:#6A9955"># 5. crear la Databricks App en el workspace</span>
# MAGIC <span style="color:#DCDCAA">agentbricks deploy</span> churn-watcher</div></div>

# COMMAND ----------

# Busca la App de Agent Bricks (puede no estar desplegada todavía) e imprime su URL.
try:
    app = w.apps.get("agent-bricks-churn-watcher")
    state = app.app_status.state if app.app_status else "?"
    print("App:", app.name, "| estado:", state, "| URL:", app.url)
except Exception as e:
    print("App 'agent-bricks-churn-watcher' todavía no existe (se crea con `agentbricks deploy`):", str(e)[:120])

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #FF3621;background:#FFF1EE;padding:10px 16px;border-radius:4px;margin:8px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#B5250F;">CONSOLA · la App</b>
# MAGIC <ol style="margin:6px 0 0 0;">
# MAGIC <li>Abre el chat con la URL impresa arriba (o: menú izquierdo › <b>Compute</b> › <b>Apps</b> › <code>agent-bricks-churn-watcher</code> › el enlace junto a <b>Running</b>).</li>
# MAGIC <li>Escribe el mensaje de "Recuerda…", luego abre un <b>chat nuevo</b> y pregunta si hay algo que alertar sobre la caída de quejas de noviembre.</li>
# MAGIC </ol></div>
# MAGIC
# MAGIC ## I · Conclusión
# MAGIC - Mismo código del agente, usado de tres formas: el job (lo corre directo), el endpoint (una API para otros sistemas) y la app (un chat para personas).
# MAGIC - El repo es el despliegue (DAB). Publicar en Slack es un paso gobernado, aprobado y con compuerta, nunca una decisión del LLM.
# MAGIC - Empezar donde nada se publica, y luego una persona aprueba cada alerta.
# MAGIC - Rollout en **shadow → gated → auto**: el modo lo decide el operador con un parámetro del job, nunca el LLM.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:20px 26px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC <div style="font-size:12px;letter-spacing:2px;opacity:.85;">CIERRE · BLOQUES 4 A 7</div>
# MAGIC <div style="font-size:22px;font-weight:800;margin-top:6px;">De un agente que funciona en mi laptop a un agente en el que el negocio puede confiar</div>
# MAGIC </div>
# MAGIC
# MAGIC | Bloque | La pregunta | Con qué respondimos |
# MAGIC |---|---|---|
# MAGIC | **4 · Acceso y aprobación humana** | ¿Qué puede tocar el agente y quién decide qué se publica? | permisos de Unity Catalog (mínimo privilegio), políticas de Unity Gateway y una persona que da clic en Aprobar en Slack |
# MAGIC | **5 · Trazas** | Cuando es lento o se equivoca, ¿dónde exactamente? | trazas de MLflow: cada turno, cada herramienta, sus entradas, salidas, tiempo y tokens |
# MAGIC | **6 · Evaluación** | ¿Es bueno en general y puedo cambiarlo con seguridad? | un examen con respuestas correctas y jueces, para comparar prompts y modelos con números |
# MAGIC | **7 · Producción** | ¿Cómo corre todos los días, para sistemas y para personas? | un paquete en Unity Catalog, un endpoint (API), un job diario, CI/CD y una app con memoria |
# MAGIC
# MAGIC **La historia completa en una línea:** el agente **propone**, una persona **aprueba**, y todo está **gobernado** (Unity Catalog), **visible** (trazas) y **medido** (evaluación).
# MAGIC
# MAGIC **En el hackatón, aplica los mismos 4 pasos a tu propio agente** (por ejemplo, un agente de atención a clientes):
# MAGIC 1. **Bloque 4 · Herramientas y permisos:** decide qué puede usar (por ejemplo "consultar el estatus de un ticket") y dale acceso solo a eso.
# MAGIC 2. **Bloque 5 · Una corrida, lee la traza:** haz una pregunta real y revisa qué herramientas llamó y con qué valores.
# MAGIC 3. **Bloque 6 · Un examen chico (la evaluación):** escribe 5 preguntas con sus respuestas correctas (ground truth), corre `mlflow.genai.evaluate` con algunos jueces y revisa los puntajes.
# MAGIC 4. **Bloque 7 · Desplegar:** solo cuando los puntajes alcancen (por ejemplo, al menos 4 de 5 correctas).
# MAGIC 5. **Después del despliegue · seguir vigilando en producción** (bloque 6, sección E): los jueces de reglas (sin datos personales, unidades, seguridad) califican una parte de las preguntas reales automáticamente. No hacen falta respuestas correctas.

# COMMAND ----------

# MAGIC %md
# MAGIC &copy; 2026 Databricks, Inc. Todos los derechos reservados. Apache, Apache Spark, Spark, the Spark Logo, Apache Iceberg, Iceberg, and the Apache Iceberg logo are trademarks of the <a href="https://www.apache.org/" target="_blank">Apache Software Foundation</a>.<br/>
# MAGIC <a href="https://databricks.com/privacy-policy" target="_blank">Privacy Policy</a> | <a href="https://databricks.com/terms-of-use" target="_blank">Terms of Use</a> | <a href="https://help.databricks.com/" target="_blank">Support</a>
