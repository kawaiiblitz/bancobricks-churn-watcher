# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:26px 28px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC   <div style="font-size:12px;letter-spacing:2px;opacity:.85;">BANCOBRICKS × DATABRICKS · TALLER DE AGENTES · AGENDA</div>
# MAGIC   <div style="font-size:30px;font-weight:800;margin-top:6px;">Construir, evaluar y desplegar agentes en Databricks</div>
# MAGIC   <div style="font-size:16px;opacity:.92;margin-top:6px;">Caso de uso: <b>Churn Watcher</b>, un agente que vigila la fuga de clientes y la retención, explica cada movimiento inesperado y publica la historia en el canal de negocio tras la aprobación de una persona</div>
# MAGIC </div>
# MAGIC
# MAGIC ## Descripción del taller
# MAGIC En dos horas llevamos un agente de la idea a producción en Databricks: decidir si conviene configurarlo (Genie Agents) o construirlo
# MAGIC (LangGraph), construirlo, darle herramientas gobernadas, protegerlo, trazarlo y evaluarlo, y desplegarlo de dos formas: Model Serving con
# MAGIC `agents.deploy()` y una Agent Bricks App con memoria en Lakebase, además de un job diario que publica en Slack las historias aprobadas.
# MAGIC
# MAGIC *BancoBricks es un banco ficticio; todos los datos son sintéticos.*
# MAGIC
# MAGIC ---
# MAGIC ## Objetivos del taller
# MAGIC Al terminar, cada participante podrá:
# MAGIC - Decidir cuándo basta con **configurar** un Genie Agent y cuándo hay que **construir** un agente con LangGraph.
# MAGIC - Escribir un agente con **ResponsesAgent**, darle herramientas de Unity Catalog y Vector Search, y controlar qué puede hacer.
# MAGIC - Aplicar **mínimo privilegio**, datos sin PII y **aprobación humana** antes de cualquier escritura.
# MAGIC - Trazar y depurar el agente con **MLflow**, y evaluarlo contra casos con respuesta conocida antes de cada cambio.
# MAGIC - Desplegarlo con `agents.deploy()` y con una Agent Bricks App, y operar un job diario con cola de aprobación y Slack.
# MAGIC
# MAGIC ---
# MAGIC ## Prerrequisitos
# MAGIC - **Python**: funciones, decoradores, diccionarios. **SQL**: `GROUP BY` y funciones de ventana (nivel de lectura).
# MAGIC - **Databricks**: notebooks y conceptos básicos de Unity Catalog. El curso de Metric Views es un plus (el agente lee Metric Views).
# MAGIC - **GenAI**: qué es un LLM y qué es un prompt. No se requiere experiencia previa con LangGraph.
# MAGIC
# MAGIC ---
# MAGIC ## Agenda (120 min)

# COMMAND ----------

# MAGIC %md
# MAGIC | # | Min | Tipo | Lección |
# MAGIC |---|---|---|---|
# MAGIC | 01 | 12 | Lectura | [Introducción y construir o configurar]($./01_Lecture_Intro_Construir_o_Configurar) |
# MAGIC | 02 | 25 | Demo | [Construir un agente personalizado con LangGraph]($./02_Demo_Agente_LangGraph) |
# MAGIC | 03 | 22 | Demo | [Dar herramientas al agente]($./03_Demo_Herramientas) |
# MAGIC | 04 | 10 | Lectura + demo | [Acceso, seguridad y human in the loop]($./04_Demo_Seguridad_Acceso_HITL) |
# MAGIC | 05 | 10 | Demo | [Trazas y depuración]($./05_Demo_Trazas_Depuracion) |
# MAGIC | 06 | 23 | Demo | [Marco de evaluación]($./06_Demo_Evaluacion) |
# MAGIC | 07 | 18 | Demo + lectura | [Despliegue, Slack y producción]($./07_Demo_Despliegue_Slack_Produccion) |
# MAGIC
# MAGIC Solo para el instructor: [00 · Setup]($./00_Setup_Instructor) (ejecutar el día anterior, ≈ 22 min la primera vez).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Requisitos
# MAGIC - **Cómputo:** notebooks serverless (probado en el ambiente serverless 4, Python 3.10).
# MAGIC - **Unity Catalog:** catálogo `bancobricks_agents` (esquemas `bb_gold`, `bb_silver`, `bb_ml`, `agent_tools` y `agents`) y un SQL warehouse serverless.
# MAGIC - **IA:** Foundation Model APIs (`databricks-claude-sonnet-5`, `databricks-qwen3-embedding-0-6b`), Vector Search y Genie.
# MAGIC - **Previews (administrador):** *Managed MCP Servers* (bloque 3) y *Agent Memory Sessions* (Agent Bricks App, bloque 7).
# MAGIC - **Slack:** un webhook de prueba guardado en el scope de secretos `bancobricks_agents` (llave `slack_webhook_url`) y la conexión HTTP de UC `slack_bancobricks`. Sin ellos, el publicador corre como dry run.
# MAGIC
# MAGIC **Arco del curso**
# MAGIC 1. **Fundamentos** (01-02): qué es un agente, construir o configurar, el ciclo de LangGraph y el contrato `ResponsesAgent`.
# MAGIC 2. **Desarrollo** (03-05): herramientas gobernadas, seguridad y aprobaciones, trazas y depuración.
# MAGIC 3. **Producción** (06-07): la evaluación como pruebas, despliegue (Serving y Agent Bricks), Slack, costo, despliegue gradual y monitoreo.
# MAGIC
# MAGIC Código fuente: el núcleo compartido del agente está en `src/churn_watcher_core` (con el punto de entrada `src/agent.py`),
# MAGIC los jobs en `src/jobs` y el Asset Bundle en `databricks.yml`.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## Arquitectura general del taller
# MAGIC
# MAGIC <svg viewBox="0 0 900 330" width="900" role="img" aria-labelledby="t0 d0" style="font-family:system-ui,sans-serif">
# MAGIC   <title id="t0">Arquitectura del Churn Watcher</title>
# MAGIC   <desc id="d0">Datos gold, funciones UC, scores de churn, Genie y Vector Search alimentan un núcleo LangGraph compartido, que se despliega en dos rutas; un job diario crea borradores en una cola de aprobación que publica en Slack</desc>
# MAGIC   <defs><marker id="ar00" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#0B2545"/></marker></defs>
# MAGIC   <rect x="10" y="10" width="300" height="205" rx="12" fill="#f1f5f9" stroke="#94a3b8"/>
# MAGIC   <text x="160" y="34" text-anchor="middle" font-weight="700" fill="#0B2545" font-size="14">Unity Catalog · capa gold (sin PII)</text>
# MAGIC   <g font-size="12">
# MAGIC     <rect x="25" y="44" width="270" height="26" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="62">bb_gold · fact_churn_daily · Metric Views</text>
# MAGIC     <rect x="25" y="78" width="270" height="26" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="96">Funciones UC: detectar · descomponer · contexto</text>
# MAGIC     <rect x="25" y="112" width="270" height="26" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="130">bb_ml: scores de churn y clientes en riesgo</text>
# MAGIC     <rect x="25" y="146" width="270" height="26" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="164">Genie space · Vector Search (documentos)</text>
# MAGIC     <rect x="25" y="180" width="270" height="26" rx="6" fill="#fff7ed" stroke="#f59e0b"/><text x="35" y="198">alert_drafts (cola de aprobación)</text>
# MAGIC   </g>
# MAGIC   <rect x="380" y="80" width="200" height="130" rx="12" fill="#0B2545"/>
# MAGIC   <text x="480" y="110" text-anchor="middle" fill="#fff" font-weight="700">churn_watcher_core</text>
# MAGIC   <text x="480" y="132" text-anchor="middle" fill="#cbd5e1" font-size="12">LangGraph StateGraph</text>
# MAGIC   <text x="480" y="152" text-anchor="middle" fill="#cbd5e1" font-size="12">prompt · herramientas · make_llm</text>
# MAGIC   <text x="480" y="180" text-anchor="middle" fill="#86efac" font-size="12">trazas MLflow + evaluación</text>
# MAGIC   <rect x="630" y="10" width="260" height="110" rx="12" fill="#2E6B4F"/>
# MAGIC   <text x="760" y="38" text-anchor="middle" fill="#fff" font-weight="700">Ruta B · Model Serving</text>
# MAGIC   <text x="760" y="60" text-anchor="middle" fill="#d1fae5" font-size="12">ResponsesAgent → agents.deploy()</text>
# MAGIC   <text x="760" y="80" text-anchor="middle" fill="#d1fae5" font-size="12">Review App · AI Gateway</text>
# MAGIC   <text x="760" y="100" text-anchor="middle" fill="#d1fae5" font-size="12">endpoint churn-watcher</text>
# MAGIC   <rect x="630" y="135" width="260" height="105" rx="12" fill="#13315C"/>
# MAGIC   <text x="760" y="163" text-anchor="middle" fill="#fff" font-weight="700">Ruta A · Agent Bricks App</text>
# MAGIC   <text x="760" y="185" text-anchor="middle" fill="#dbeafe" font-size="12">agentbricks dev / deploy · chat UI</text>
# MAGIC   <text x="760" y="205" text-anchor="middle" fill="#dbeafe" font-size="12">memoria: sesiones Lakebase + largo plazo</text>
# MAGIC   <rect x="10" y="250" width="240" height="70" rx="12" fill="#e0f2fe" stroke="#0284c7"/>
# MAGIC   <text x="130" y="276" text-anchor="middle" fill="#075985" font-weight="700" font-size="13">Job diario (DAB)</text>
# MAGIC   <text x="130" y="296" text-anchor="middle" fill="#075985" font-size="12">detect_and_propose · rollout_mode</text>
# MAGIC   <rect x="300" y="250" width="230" height="70" rx="12" fill="#fff7ed" stroke="#f59e0b"/>
# MAGIC   <text x="415" y="276" text-anchor="middle" fill="#92400e" font-weight="700" font-size="13">Cola de aprobación</text>
# MAGIC   <text x="415" y="296" text-anchor="middle" fill="#92400e" font-size="12">SHADOW · PROPOSED · APPROVED</text>
# MAGIC   <rect x="580" y="250" width="150" height="70" rx="12" fill="#B23A20"/>
# MAGIC   <text x="655" y="276" text-anchor="middle" fill="#fff" font-weight="700" font-size="13">Persona</text>
# MAGIC   <text x="655" y="296" text-anchor="middle" fill="#fde68a" font-size="12">aprueba</text>
# MAGIC   <rect x="760" y="250" width="130" height="70" rx="12" fill="#4A154B"/>
# MAGIC   <text x="825" y="276" text-anchor="middle" fill="#fff" font-weight="700" font-size="13">Slack</text>
# MAGIC   <text x="825" y="296" text-anchor="middle" fill="#e9d5ff" font-size="12">publish_approved</text>
# MAGIC   <g stroke="#0B2545" stroke-width="2" marker-end="url(#ar00)" fill="none">
# MAGIC     <line x1="310" y1="150" x2="378" y2="150"/>
# MAGIC     <line x1="580" y1="115" x2="628" y2="70"/>
# MAGIC     <line x1="580" y1="160" x2="628" y2="190"/>
# MAGIC     <line x1="130" y1="250" x2="130" y2="222" stroke-dasharray="4 3"/>
# MAGIC     <line x1="250" y1="285" x2="298" y2="285"/>
# MAGIC     <line x1="530" y1="285" x2="578" y2="285"/>
# MAGIC     <line x1="735" y1="285" x2="758" y2="285"/>
# MAGIC   </g>
# MAGIC   <text x="130" y="240" text-anchor="middle" fill="#475569" font-size="11">llama al agente registrado</text>
# MAGIC </svg>
# MAGIC
# MAGIC Cada bloque del taller construye una parte de este diagrama: el núcleo (02), las herramientas (03), la seguridad (04), las trazas (05),
# MAGIC la evaluación (06) y los despliegues, el job y Slack (07).

# COMMAND ----------

# MAGIC %md
# MAGIC &copy; 2026 Databricks, Inc. All rights reserved. Apache, Apache Spark, Spark, the Spark Logo, Apache Iceberg, Iceberg, and the Apache Iceberg logo are trademarks of the <a href="https://www.apache.org/" target="_blank">Apache Software Foundation</a>.<br/>
# MAGIC <a href="https://databricks.com/privacy-policy" target="_blank">Privacy Policy</a> | <a href="https://databricks.com/terms-of-use" target="_blank">Terms of Use</a> | <a href="https://help.databricks.com/" target="_blank">Support</a>
