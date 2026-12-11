# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:22px 26px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC   <div style="font-size:12px;letter-spacing:2px;opacity:.85;">BANCOBRICKS × DATABRICKS · TALLER DE AGENTES · BLOQUE 2 DE 7 · 25 MIN</div>
# MAGIC   <div style="font-size:28px;font-weight:800;margin-top:6px;">Demo · Construir un agente con LangGraph</div>
# MAGIC   <div style="font-size:15px;opacity:.92;margin-top:6px;">Prompt, estado, el bucle de llamadas a herramientas, y envolverlo en <code style="background:rgba(255,255,255,.18);color:#fff;border:none;">ResponsesAgent</code> para que Databricks lo pueda servir</div>
# MAGIC </div>
# MAGIC
# MAGIC ## Overview
# MAGIC En el bloque 1 decidimos que **Churn Watcher** tiene que *construirse*, no solo configurarse: corre con un calendario, sigue un método
# MAGIC determinista (detectar → descomponer → explicar → clasificar) y debe pedir aprobación antes de publicar nada.
# MAGIC Aquí construimos su cerebro: un grafo de **LangGraph** que alterna entre el LLM y sus herramientas. Después lo envolvemos en la
# MAGIC interfaz **`ResponsesAgent`** de MLflow, el contrato que entienden Model Serving, la Review App y el arnés de evaluación.
# MAGIC
# MAGIC ## Objetivos de aprendizaje
# MAGIC 1. Explicar las cuatro piezas de un agente LangGraph: **estado**, **nodo del modelo**, **nodo de herramientas** y **arista condicional**.
# MAGIC 2. Construir y correr un bucle mínimo de llamadas a herramientas sobre los KPIs de retención de BancoBricks.
# MAGIC 3. Usar el grafo de producción (`churn_watcher_core`), compartido por las dos rutas de despliegue.
# MAGIC 4. Envolver el grafo en un `ResponsesAgent` y llamar `predict` / `predict_stream`.
# MAGIC 5. Correr el mismo grafo en el bucle interno de Agent Bricks (`agentbricks dev`).

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## REQUERIDO · Cómputo
# MAGIC <div style="border-left:4px solid #f44336;background:#ffebee;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#c62828;">Selecciona Serverless</b> (arriba a la derecha → Connect → Serverless). Probado en serverless environment 4.
# MAGIC Requisito previo: <code>00_Setup_Instructor</code> ya se ejecutó en este workspace.</div>

# COMMAND ----------

# MAGIC %md ## A · Setup del taller
# MAGIC ### A1. Instalar las dependencias fijadas

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0 langgraph==1.2.22 databricks-langchain==0.21.0 databricks-agents==1.13.0 databricks-sdk==0.170.0
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md ### A2. Cargar la configuración del taller

# COMMAND ----------

import os, sys, json
sys.path.insert(0, os.path.abspath("./Includes"))
import course

cfg = course.setup(spark, dbutils)          # también agrega ../src al sys.path y exporta las variables CHURN_WATCHER_*
CATALOG = cfg["catalog"]
import mlflow
mlflow.set_experiment(cfg["experiment"])
mlflow.langchain.autolog()                  # cada corrida de abajo queda trazada (el bloque 5 profundiza en las trazas)
print(json.dumps({k: cfg.get(k) for k in ("catalog", "llm_endpoint", "genie_space_id", "vs_index")}, indent=2))

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## B · Anatomía de un agente LangGraph
# MAGIC
# MAGIC <svg viewBox="0 0 760 170" width="760" role="img" aria-labelledby="t1 d1" style="font-family:system-ui,sans-serif">
# MAGIC   <title id="t1">Bucle del agente</title><desc id="d1">START va al nodo agent; si el modelo pide herramientas se ejecuta el nodo tools y regresa a agent; si no, END</desc>
# MAGIC   <defs><marker id="a" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#13315C"/></marker></defs>
# MAGIC   <rect x="10" y="60" width="90" height="44" rx="22" fill="#e8edf5" stroke="#13315C"/><text x="55" y="87" text-anchor="middle" font-size="14">START</text>
# MAGIC   <rect x="170" y="50" width="170" height="64" rx="10" fill="#13315C"/><text x="255" y="78" text-anchor="middle" fill="#fff" font-size="15" font-weight="700">agent (LLM)</text><text x="255" y="98" text-anchor="middle" fill="#cfe" font-size="12">prompt + mensajes → ¿tool calls?</text>
# MAGIC   <rect x="440" y="10" width="170" height="54" rx="10" fill="#2E6B4F"/><text x="525" y="35" text-anchor="middle" fill="#fff" font-size="15" font-weight="700">tools</text><text x="525" y="53" text-anchor="middle" fill="#dfe" font-size="12">funciones UC · VS · Genie</text>
# MAGIC   <rect x="440" y="110" width="90" height="44" rx="22" fill="#e8edf5" stroke="#13315C"/><text x="485" y="137" text-anchor="middle" font-size="14">END</text>
# MAGIC   <line x1="100" y1="82" x2="168" y2="82" stroke="#13315C" stroke-width="2" marker-end="url(#a)"/>
# MAGIC   <path d="M340,70 C390,40 400,37 438,37" stroke="#13315C" stroke-width="2" fill="none" marker-end="url(#a)"/><text x="360" y="40" font-size="12">pide herramientas</text>
# MAGIC   <path d="M525,64 C520,90 400,100 342,95" stroke="#2E6B4F" stroke-width="2" fill="none" marker-end="url(#a)"/><text x="420" y="92" font-size="12" fill="#2E6B4F">resultados</text>
# MAGIC   <path d="M340,105 C380,130 400,132 438,132" stroke="#13315C" stroke-width="2" fill="none" marker-end="url(#a)"/><text x="350" y="146" font-size="12">respuesta final</text>
# MAGIC   <text x="640" y="80" font-size="12" fill="#555">Estado = lista de mensajes</text><text x="640" y="96" font-size="12" fill="#555">(reducer add_messages)</text>
# MAGIC </svg>
# MAGIC
# MAGIC | Pieza | Qué es | En Churn Watcher |
# MAGIC |---|---|---|
# MAGIC | **Estado** | Diccionario tipado que viaja por el grafo; un *reducer* decide cómo se mezclan las actualizaciones | `messages` (se agregan con `add_messages`) |
# MAGIC | **Nodo del modelo** | Llama al LLM con el prompt del sistema + los mensajes; puede emitir `tool_calls` | Claude Sonnet 5 en Databricks |
# MAGIC | **Nodo de herramientas** | Ejecuta las herramientas pedidas y agrega sus resultados | Funciones UC, Vector Search, Genie, `propose_retention_alert` |
# MAGIC | **Arista condicional** | Envía a `tools` mientras el modelo pida herramientas; si no, a `END` | `route()` |

# COMMAND ----------

# MAGIC %md
# MAGIC ### B1. El modelo
# MAGIC `ChatDatabricks` habla con un endpoint de serving de Databricks (Foundation Model API, modelo externo o tu propio modelo).
# MAGIC Nota: **los endpoints de Claude 5.x rechazan `temperature`**, así que no la pasamos.

# COMMAND ----------

from databricks_langchain import ChatDatabricks

llm = ChatDatabricks(endpoint=cfg["llm_endpoint"])
print(llm.invoke("En una frase: ¿qué es un cliente en riesgo de churn?").content)

# COMMAND ----------

# MAGIC %md
# MAGIC ### B2. Una primera herramienta
# MAGIC Una herramienta es una función **más una descripción**. El LLM nunca ve el código, solo el nombre, el docstring y el esquema
# MAGIC de argumentos. Empezamos con una herramienta pequeña de Python que lee la **Metric View** gobernada con `MEASURE()`.

# COMMAND ----------

from langchain_core.tools import tool

@tool
def daily_retention_kpis(date: str, region: str = "ALL") -> str:
    """Daily BancoBricks retention KPIs for one date (YYYY-MM-DD): account closures and credit cards cancelled, for one
    region (CDMX, Monterrey, Guadalajara, Puebla, Merida) or ALL. Use it to get the actual numbers of a given day."""
    where = f"event_date = DATE'{date}'" + ("" if region == "ALL" else f" AND region = '{region}'")
    row = spark.sql(f"""SELECT CAST(MEASURE(account_closures) AS BIGINT) AS closures,
                               CAST(MEASURE(card_cancellations) AS BIGINT) AS cards_cancelled
                        FROM {CATALOG}.bb_gold.mv_retention_kpis WHERE {where}""").first()
    return json.dumps({"date": date, "region": region, "account_closures": row.closures, "card_cancellations": row.cards_cancelled})

print(daily_retention_kpis.name, "|", daily_retention_kpis.description[:80], "|", daily_retention_kpis.args)
print(daily_retention_kpis.invoke({"date": "2026-12-01", "region": "Monterrey"}))

# COMMAND ----------

# MAGIC %md ### B3. Estado, nodos y la arista condicional

# COMMAND ----------

from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]     # reducer: agrega, no sobrescribe

tools = [daily_retention_kpis]
llm_with_tools = llm.bind_tools(tools)                      # el modelo ahora "conoce" los esquemas de las herramientas
PROMPT = "Eres un asistente de KPIs de retención de BancoBricks. Los datos terminan el 2026-12-07. Usa herramientas para cada número."

def agent_node(state: State):
    return {"messages": [llm_with_tools.invoke([SystemMessage(PROMPT), *state["messages"]])]}

def route(state: State):
    return "tools" if state["messages"][-1].tool_calls else END

g = StateGraph(State)
g.add_node("agent", agent_node)
g.add_node("tools", ToolNode(tools))
g.add_edge(START, "agent")
g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
g.add_edge("tools", "agent")
mini = g.compile()
print(mini.get_graph().draw_mermaid())

# COMMAND ----------

# MAGIC %md
# MAGIC ### B4. Ejecutarlo y ver el bucle
# MAGIC `stream_mode="updates"` emite un evento por cada nodo que se ejecuta: puedes *ver* los saltos agent → tools → agent.

# COMMAND ----------

for event in mini.stream({"messages": [("user", "Compara los cierres de cuenta en Monterrey el 2026-12-01 contra el 2026-11-24.")]},
                         stream_mode="updates"):
    for node, update in event.items():
        m = update["messages"][-1]
        print(f"[{node}]", (m.tool_calls if getattr(m, "tool_calls", None) else str(m.content)[:300]))

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC Observa que el modelo llamó a la herramienta **dos veces en paralelo** (una por fecha) y luego respondió.
# MAGIC Ese es todo el patrón del agente. Lo demás (mejores herramientas, un método en el prompt, guardrails) es ingeniería encima.
# MAGIC <div style="border-left:4px solid #ff9800;background:#fff3e0;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#ef6c00;">ATENCIÓN:</b> esta herramienta de juguete arma SQL con f-strings. Sirve para una demo, no para producción: en el bloque 3 las herramientas
# MAGIC se convierten en <b>funciones de Unity Catalog</b> (parámetros tipados, gobernadas, reutilizables por Genie, SQL u otros agentes).</div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## C · El grafo de producción: `churn_watcher_core`
# MAGIC
# MAGIC El repositorio mantiene **un** solo núcleo del agente y dos puntos de entrada delgados (sin desfase entre ambientes):
# MAGIC
# MAGIC | Archivo | Rol |
# MAGIC |---|---|
# MAGIC | `src/churn_watcher_core/graph.py` | el mismo StateGraph que acabas de construir + soporte async |
# MAGIC | `src/churn_watcher_core/prompts.py` | **v1** (ingenua) y **v2** (runbook: detectar → descomponer → explicar → clasificar → publicar) |
# MAGIC | `src/churn_watcher_core/tools.py` | funciones UC, Vector Search, Genie, `propose_retention_alert` |
# MAGIC | `src/agent.py` | **Ruta B** · `ResponsesAgent` → Model Serving (`agents.deploy()`) |
# MAGIC | `churn_watcher_agentbricks/` | **Ruta A** · App de Agent Bricks (`agentbricks dev / deploy`) con memoria en Lakebase |

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from churn_watcher_core import Settings, build_graph, build_tools, system_prompt

w = WorkspaceClient()
settings = Settings()                      # lee las variables CHURN_WATCHER_* que exporta course.setup()
prod_tools = build_tools(settings, w)
print([t.name.split("__")[-1] for t in prod_tools])
print(system_prompt("v2", as_of_date=settings.as_of_date, data_end_date=settings.data_end_date)[:900], "...")

# COMMAND ----------

watcher = build_graph(ChatDatabricks(endpoint=settings.llm_endpoint), prod_tools,
                      system_prompt("v2", as_of_date=settings.as_of_date, data_end_date=settings.data_end_date))
result = watcher.invoke({"messages": [("user", "¿Qué pasó con los cierres de cuenta la semana pasada?")]},
                        {"recursion_limit": 24})
course.print_run(result["messages"])

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretación.** El agente siguió el método del prompt: *detectó* el pico de cierres en Monterrey de la semana del 1 al 7 de diciembre,
# MAGIC lo *descompuso* por segmento (`payroll` explica ~94 % del cambio, +71 % contra su base), lo *explicó* con el calendario de eventos
# MAGIC (el evento `E05`, nueva comisión mensual de MXN 89 en cuentas de nómina, piloto de Monterrey) y lo *clasificó* (severidad alta, causa interna;
# MAGIC dueños `@pricing-team` y `@retention-team`). Además dimensionó a los clientes en riesgo con `get_at_risk_customers`.
# MAGIC Los números vienen de las herramientas: el LLM solo razona y redacta. Tu corrida puede tener más o menos llamadas, pero el método es el mismo.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## D · Envolverlo en `ResponsesAgent`
# MAGIC
# MAGIC Databricks sirve los agentes a través de la interfaz **`ResponsesAgent`** de MLflow (compatible con *Responses* de OpenAI).
# MAGIC Implementarla te da, sin esfuerzo extra: Model Serving, la **Review App**, el AI Playground, `mlflow.genai.evaluate` y streaming.
# MAGIC `src/agent.py` tiene unas 40 líneas:
# MAGIC
# MAGIC ```python
# MAGIC class ChurnWatcherAgent(ResponsesAgent):
# MAGIC     def predict(self, request):                       # no streaming = juntar el stream
# MAGIC         outputs = [e.item for e in self.predict_stream(request) if e.type == "response.output_item.done"]
# MAGIC         return ResponsesAgentResponse(output=outputs, custom_outputs=request.custom_inputs)
# MAGIC
# MAGIC     def predict_stream(self, request):
# MAGIC         graph = self._ensure(request)                 # se construye de forma diferida: las credenciales solo existen al servir
# MAGIC         messages = to_chat_completions_input([m.model_dump() for m in request.input])
# MAGIC         for _, update in graph.stream({"messages": messages}, config, stream_mode=["updates"]):
# MAGIC             for node_data in update.values():
# MAGIC                 yield from output_to_responses_items_stream(node_data["messages"])   # LangChain → items de Responses
# MAGIC
# MAGIC AGENT = ChurnWatcherAgent()
# MAGIC mlflow.models.set_model(AGENT)                         # "modelos desde código": MLflow registra el ARCHIVO, no un pickle
# MAGIC ```
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">NOTA:</b> <b>Modelos desde código</b> evita serializar clientes o credenciales. En el bloque 7 registramos este archivo con
# MAGIC <code>code_paths=[churn_watcher_core]</code> y la lista de <code>resources</code> de Databricks que toca (passthrough de autenticación).</div>

# COMMAND ----------

from agent import AGENT     # src/agent.py

response = AGENT.predict({"input": [{"role": "user", "content": "¿Subieron los cierres de cuenta esta semana contra la anterior? Responde en 4 líneas."}]})
for item in response.output:
    d = item.model_dump() if hasattr(item, "model_dump") else item
    label = d.get("name", "").split("__")[-1] if d["type"] == "function_call" else ""
    print(f"{d['type']:<22} {label:<24} {str(d.get('arguments') or d.get('output') or d.get('content'))[:150]}")

# COMMAND ----------

# MAGIC %md
# MAGIC La salida es una lista de **items de Responses**: `function_call` → `function_call_output` → `message`. Todos los clientes
# MAGIC (la Review App, el Playground, tu bot de Slack, un job) consumen este mismo contrato. Si ves un `function_call_output` con `Error`
# MAGIC seguido de otro `function_call`, es normal: el error de la herramienta es un resultado más para el modelo, que lo lee y reintenta
# MAGIC (en esta corrida faltó `start_date`). El streaming entrega los mismos items de forma incremental:

# COMMAND ----------

for ev in AGENT.predict_stream({"input": [{"role": "user", "content": "¿Hubo algún pico de quejas el 2026-11-25? Una línea."}]}):
    if ev.type == "response.output_item.done":
        print("item.done:", ev.item.get("type") if isinstance(ev.item, dict) else ev.item.type)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## E · El bucle interno con la CLI de Agent Bricks
# MAGIC
# MAGIC El **mismo grafo** también corre como App de Databricks a través de la CLI de Agent Bricks (`churn_watcher_agentbricks/`).
# MAGIC Su `agent/agent.py` simplemente llama a `churn_watcher_core.build_graph(...)` y agrega las piezas administradas de Agent Bricks:
# MAGIC runtime durable, interfaz de chat, **sesiones en Lakebase** (checkpointer) y herramientas de **memoria de largo plazo**.
# MAGIC
# MAGIC Se corre en tu laptop (terminal, no notebook):
# MAGIC ```bash
# MAGIC cd churn_watcher_agentbricks
# MAGIC ../scripts/sync_core.sh                         # copia el núcleo compartido al proyecto de la App
# MAGIC agentbricks -p <tu-perfil> dev                  # http://localhost:8000 → interfaz de chat + trazas MLflow locales
# MAGIC curl -s localhost:8000/api/invocations -H 'Content-Type: application/json' \
# MAGIC   -d '{"id":"'$(uuidgen)'","session_id":"demo","input":[{"role":"user","content":"¿Por qué subieron las quejas el 25 de noviembre?"}]}'
# MAGIC ```
# MAGIC
# MAGIC | | `agentbricks dev` (bucle interno) | `agentbricks deploy` (App) |
# MAGIC |---|---|---|
# MAGIC | Corre en | tu laptop (`databricks apps run-local`) | App de Databricks `agent-bricks-churn-watcher` |
# MAGIC | Trazas | MLflow local (sqlite) | experimento de MLflow del workspace |
# MAGIC | Historial de la conversación | en el proceso | **Lakebase session store** |
# MAGIC | Memoria de largo plazo | apagada | **Lakebase memory store** (por usuario) |
# MAGIC
# MAGIC <div style="border-left:4px solid #4caf50;background:#e8f5e9;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#2e7d32;">TIP:</b> itera el prompt y las herramientas con <code>agentbricks dev</code> (segundos), evalúa en un notebook (bloque 6)
# MAGIC y solo entonces despliega. Las dos rutas se comparan lado a lado en el bloque 7.</div>

# COMMAND ----------

# MAGIC %md
# MAGIC ## F · Conclusión
# MAGIC - Un agente = **LLM + herramientas + un bucle + estado**. LangGraph hace explícita y testeable cada pieza.
# MAGIC - La calidad de Churn Watcher viene de su **método** (prompt v2) y de sus **herramientas**, no del bucle en sí.
# MAGIC - `ResponsesAgent` es el contrato de serving: implementa `predict_stream` y llama `mlflow.models.set_model(...)`.
# MAGIC - Un núcleo, dos rutas de despliegue: App de Agent Bricks (chat + memoria) y Model Serving (jobs, Review App, AI Gateway).
# MAGIC
# MAGIC **Siguiente → 03 · Dar herramientas al agente.**

# COMMAND ----------

# MAGIC %md
# MAGIC &copy; 2026 Databricks, Inc. All rights reserved. Apache, Apache Spark, Spark, the Spark Logo, Apache Iceberg, Iceberg, and the Apache Iceberg logo are trademarks of the <a href="https://www.apache.org/" target="_blank">Apache Software Foundation</a>.<br/>
# MAGIC <a href="https://databricks.com/privacy-policy" target="_blank">Privacy Policy</a> | <a href="https://databricks.com/terms-of-use" target="_blank">Terms of Use</a> | <a href="https://help.databricks.com/" target="_blank">Support</a>
