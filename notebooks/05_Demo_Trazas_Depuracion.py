# Databricks notebook source
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:22px 26px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC   <div style="font-size:12px;letter-spacing:2px;opacity:.85;">BANCOBRICKS × DATABRICKS · TALLER DE AGENTES · BLOQUE 5 DE 7 · 10 MIN</div>
# MAGIC   <div style="font-size:28px;font-weight:800;margin-top:6px;">Demo · Trazas y depuración</div>
# MAGIC   <div style="font-size:15px;opacity:.92;margin-top:6px;">Usar las trazas de MLflow para ver cada paso y cada herramienta, y saber dónde se va el tiempo y los tokens</div>
# MAGIC </div>
# MAGIC
# MAGIC ## Objetivos de aprendizaje
# MAGIC 1. Capturar trazas automáticamente (`mlflow.langchain.autolog`) y navegarlas en la interfaz.
# MAGIC 2. Leer una traza como datos: spans, entradas y salidas, latencia y tokens.
# MAGIC 3. Depurar una **llamada incorrecta a una herramienta** comparando trazas (un `region_filter` que falta, o un grano equivocado).
# MAGIC 4. Encontrar **qué span** explica un pico de latencia.
# MAGIC
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">Qué hacemos aquí, en orden:</b> (1) correr el agente una vez y abrir su traza, (2) ver a dónde se van los segundos,
# MAGIC (3) comparar el prompt v1 contra el v2, (4) entender por qué una herramienta mal usada dio una respuesta equivocada, (5) ver cuánto cuesta
# MAGIC cada corrida en tokens.<br>
# MAGIC Este notebook solo <b>lee</b>: no publica nada ni escribe en <code>alert_drafts</code>, así que es seguro correrlo de arriba abajo.</div>

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0 langgraph==1.2.22 databricks-langchain==0.21.0 databricks-agents==1.13.0 databricks-sdk==0.170.0
# MAGIC %restart_python

# COMMAND ----------

import os, sys, json
sys.path.insert(0, os.path.abspath("./Includes"))
import course
cfg = course.setup(spark, dbutils)
import mlflow, pandas as pd
mlflow.set_experiment(cfg["experiment"])
mlflow.langchain.autolog()          # una línea: cada llamada de LangChain/LangGraph se convierte en una traza

from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks
from churn_watcher_core import Settings, build_graph, build_tools, system_prompt
w = WorkspaceClient()
settings = Settings()
tools = build_tools(settings, w, include_alerts=False)      # este notebook nunca escribe borradores
llm = ChatDatabricks(endpoint=settings.llm_endpoint)
def agent_for(version):
    return build_graph(llm, tools, system_prompt(version, as_of_date=settings.as_of_date, data_end_date=settings.data_end_date))

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">Cómo se activan las trazas: una línea, en la celda de arriba.</b>
# MAGIC <pre style="background:#fff;border:1px solid #cbd5e1;border-radius:4px;padding:8px 10px;margin:8px 0;font-size:13px;">mlflow.set_experiment(cfg["experiment"])   # a qué experimento van las trazas
# MAGIC mlflow.langchain.autolog()                 # desde aquí, cada corrida de LangChain / LangGraph queda trazada</pre>
# MAGIC Con eso, cada vez que el agente corre, MLflow guarda <b>una traza</b> con cada llamada al modelo y a cada herramienta: qué entró, qué salió, cuánto tardó y cuántos tokens usó.
# MAGIC No hay que cambiar el código del agente ni agregar <code>print</code>. Las trazas se ven debajo de la celda que corre el agente y en <b>Experiments › Traces</b>.<br>
# MAGIC <b>Otros frameworks:</b> hay una línea equivalente para cada uno, por ejemplo <code>mlflow.openai.autolog()</code>. Para código propio, se decora la función con <code>@mlflow.trace</code>.
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## A0 · Qué es una traza (antes de abrir una)
# MAGIC
# MAGIC Churn Watcher tarda decenas de segundos en responder. ¿Dónde se van esos segundos? ¿Es pensar o es esperar?
# MAGIC Sin una traza solo puedes adivinar, y la suposición habitual ("el modelo es lento, probemos uno más chico") suele estar mal.
# MAGIC
# MAGIC Una **traza** es el registro de una pregunta al agente, paso a paso. Cada paso se llama **span**, y hay dos tipos:
# MAGIC
# MAGIC | Tipo de span | Qué es | En la línea de tiempo |
# MAGIC |---|---|---|
# MAGIC | `CHAT_MODEL` | El modelo lee todo lo anterior y decide qué hacer después | barras oscuras |
# MAGIC | `TOOL` | Una herramienta se ejecuta (por ejemplo, una función UC) y devuelve datos | barras rojas |
# MAGIC
# MAGIC Cada span guarda lo que entró (**inputs**), lo que salió (**outputs**) y cuánto tardó.
# MAGIC
# MAGIC Dos reglas para leer cualquier traza:
# MAGIC 1. **El tiempo total no es la suma de los spans.** Algunos spans `TOOL` corren al mismo tiempo. Dos herramientas de 25 s y 26 s
# MAGIC    que corren juntas cuestan 26 s, no 51 s.
# MAGIC 2. **Busca la barra más larga.** Es el primer paso que hay que acelerar.

# COMMAND ----------

# MAGIC %md
# MAGIC ## A · Una corrida trazada
# MAGIC Corre el agente una vez. La salida de la celda muestra el **widget de trazas**: navega `agent → tools → agent`, abre cada span de herramienta
# MAGIC y revisa sus entradas (los argumentos de la función UC) y sus salidas.

# COMMAND ----------

QUESTION = "¿Subieron los cierres de cuenta la semana pasada? ¿En qué segmento?"
out = agent_for("v2").invoke({"messages": [("user", QUESTION)]}, {"recursion_limit": 24})
trace_v2 = mlflow.get_last_active_trace_id()
mlflow.set_trace_tag(trace_v2, "prompt_version", "v2")
print(course.final_text(out["messages"])[:800])

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC Línea de tiempo de la traza de la corrida de prueba (duraciones medidas; el total ≈ 51 s):
# MAGIC <svg viewBox="0 0 751 150" width="751" role="img" aria-labelledby="tl1 tld1" style="font-family:system-ui,sans-serif;max-width:100%">
# MAGIC   <title id="tl1">Línea de tiempo de una traza</title><desc id="tld1">Barras por span: el modelo en azul oscuro y las herramientas en rojo. Los spans de herramientas de un mismo turno corren en paralelo.</desc>
# MAGIC   <line x1="110" y1="22" x2="110" y2="136" stroke="#e0e0e0"/><text x="110" y="148" text-anchor="middle" font-size="11" fill="#666">0 s</text>
# MAGIC   <line x1="230" y1="22" x2="230" y2="136" stroke="#e0e0e0"/><text x="230" y="148" text-anchor="middle" font-size="11" fill="#666">10 s</text>
# MAGIC   <line x1="350" y1="22" x2="350" y2="136" stroke="#e0e0e0"/><text x="350" y="148" text-anchor="middle" font-size="11" fill="#666">20 s</text>
# MAGIC   <line x1="470" y1="22" x2="470" y2="136" stroke="#e0e0e0"/><text x="470" y="148" text-anchor="middle" font-size="11" fill="#666">30 s</text>
# MAGIC   <line x1="590" y1="22" x2="590" y2="136" stroke="#e0e0e0"/><text x="590" y="148" text-anchor="middle" font-size="11" fill="#666">40 s</text>
# MAGIC   <line x1="710" y1="22" x2="710" y2="136" stroke="#e0e0e0"/><text x="710" y="148" text-anchor="middle" font-size="11" fill="#666">50 s</text>
# MAGIC   <rect x="110.0" y="30" width="31.9" height="34" rx="3" fill="#13315C"/>
# MAGIC   <rect x="141.9" y="84" width="2.0" height="34" rx="3" fill="#B23A20"/>
# MAGIC   <rect x="142.8" y="30" width="21.0" height="34" rx="3" fill="#13315C"/>
# MAGIC   <rect x="163.7" y="84" width="26.7" height="34" rx="3" fill="#B23A20"/>
# MAGIC   <rect x="190.4" y="30" width="79.3" height="34" rx="3" fill="#13315C"/>
# MAGIC   <rect x="269.7" y="84" width="54.9" height="34" rx="3" fill="#B23A20"/>
# MAGIC   <rect x="324.6" y="30" width="101.6" height="34" rx="3" fill="#13315C"/>
# MAGIC   <rect x="426.2" y="84" width="28.8" height="34" rx="3" fill="#B23A20"/>
# MAGIC   <rect x="455.0" y="30" width="266.9" height="34" rx="3" fill="#13315C"/>
# MAGIC   <text x="8" y="52" font-size="12" font-weight="700" fill="#13315C">CHAT_MODEL</text><text x="8" y="106" font-size="12" font-weight="700" fill="#B23A20">TOOL</text>
# MAGIC </svg>
# MAGIC
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">Cómo leer la salida de arriba:</b> primero la respuesta del agente, luego el <b>widget de traza</b>.
# MAGIC En <b>Summary</b> la traza es una lista de spans en orden. Cada línea <code>ChatDatabricks</code> (<code>CHAT_MODEL</code>) inicia un turno nuevo;
# MAGIC las líneas <code>TOOL</code> debajo son las herramientas que el modelo pidió en ese turno, y corren <b>al mismo tiempo</b>.
# MAGIC Así se ve la corrida de prueba de este notebook (tu corrida tendrá números distintos; léela igual):
# MAGIC <table style="font-size:13px;margin:8px 0;border-collapse:collapse;">
# MAGIC <tr style="background:#bbdefb;"><th style="padding:3px 8px;text-align:left;">Turno</th><th style="padding:3px 8px;text-align:left;">Span</th><th style="padding:3px 8px;">Tiempo</th><th style="padding:3px 8px;text-align:left;">Qué significa</th></tr>
# MAGIC <tr><td style="padding:3px 8px;">1</td><td><b>ChatDatabricks</b></td><td>2.7 s</td><td>El modelo lee la pregunta y pide <code>detect_churn_anomalies</code></td></tr>
# MAGIC <tr><td style="padding:3px 8px;">1</td><td style="padding:3px 8px 3px 24px;">detect_churn_anomalies (sin <code>start_date</code>)</td><td>0.07 s</td><td>Falla en un instante: la función exige todos los argumentos. El modelo lo lee como resultado</td></tr>
# MAGIC <tr><td style="padding:3px 8px;">2</td><td><b>ChatDatabricks</b></td><td>1.7 s</td><td>Reintenta con <code>start_date</code> = 2026-10-01</td></tr>
# MAGIC <tr><td style="padding:3px 8px;">2</td><td style="padding:3px 8px 3px 24px;">detect_churn_anomalies</td><td>2.2 s</td><td>Encuentra el episodio: Monterrey, cierres +16.7 % contra su base</td></tr>
# MAGIC <tr><td style="padding:3px 8px;">3</td><td><b>ChatDatabricks</b></td><td>6.6 s</td><td>Pide descomponer por segmento, canal y rango de edad, y el contexto de negocio</td></tr>
# MAGIC <tr><td style="padding:3px 8px 3px 24px;">decompose_churn_change ×3 + get_business_context</td><td></td><td>4.6 s (en paralelo)</td><td>Payroll explica 94 % del cambio; evento E05 (nueva comisión de nómina)</td></tr>
# MAGIC <tr><td style="padding:3px 8px;">4</td><td><b>ChatDatabricks</b></td><td>8.5 s</td><td>Pide dimensionar a los clientes en riesgo y buscar el runbook</td></tr>
# MAGIC <tr><td style="padding:3px 8px 3px 24px;">get_at_risk_customers + search_bank_knowledge</td><td></td><td>2.4 s (en paralelo)</td><td>2,987 clientes de nómina evaluados en Monterrey, 10.3 % en riesgo alto</td></tr>
# MAGIC <tr><td style="padding:3px 8px;">5</td><td><b>ChatDatabricks</b></td><td><b>22.2 s</b></td><td><b>Escribe la respuesta final.</b> Es el span más largo de la corrida, y no es una herramienta</td></tr>
# MAGIC </table>
# MAGIC Total ≈ <b>51 s</b>. Sumando todos los spans salen 59 s; los ~8 s de diferencia son herramientas que corrieron en paralelo.
# MAGIC Aquí el cuello de botella es el <b>modelo</b> (71 % del tiempo de los spans), no las herramientas: intuir eso es difícil, y por eso se mide.<br>
# MAGIC Haz clic en cualquier línea de herramienta para ver sus <b>Inputs</b> (los argumentos que eligió el modelo) y sus <b>Outputs</b> (lo que devolvió).
# MAGIC La traza también queda guardada en <b>Experiments › Traces</b>.</div>

# COMMAND ----------

# MAGIC %md ## B · Leer la traza como datos
# MAGIC La misma traza como tabla: una fila por span, con su tipo y su duración en ms.

# COMMAND ----------

def span_table(trace_id):
    t = mlflow.get_trace(trace_id)
    rows = []
    for s in t.data.spans:
        rows.append({"span": s.name, "type": str(s.span_type), "ms": round((s.end_time_ns - s.start_time_ns) / 1e6),
                     "inputs": json.dumps(s.inputs, default=str)[:140] if s.span_type == "TOOL" else ""})
    return t, pd.DataFrame(rows)

t2, spans_v2 = span_table(trace_v2)
print("latencia total:", t2.info.execution_duration, "ms | tokens:", t2.info.token_usage)
display(spans_v2[spans_v2["type"].isin(["TOOL", "CHAT_MODEL"])])

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B1. ¿A dónde se va el tiempo?
# MAGIC Suma el tiempo de los spans por tipo. En los agentes los culpables habituales son (1) **muchas idas y vueltas con el LLM** (cada salto de herramienta
# MAGIC es una llamada más al modelo), (2) una **herramienta lenta** (arranque en frío del warehouse, una consulta pesada) y (3) **salidas largas**.
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">Cómo usarlo en el día a día:</b> si las pausas de <code>CHAT_MODEL</code> se repiten entre trazas, compáralas con el rate limit
# MAGIC del endpoint (AI Gateway, bloque 7) antes de afinar el agente. Y si una función UC tarda mucho la primera vez y mucho menos después,
# MAGIC es el arranque del warehouse, no el modelo.</div>

# COMMAND ----------

by_type = spans_v2[spans_v2["type"].isin(["TOOL", "CHAT_MODEL"])].groupby("type")["ms"].agg(["count", "sum", "max"])
display(by_type.reset_index())
slowest = spans_v2[spans_v2["type"].isin(["TOOL", "CHAT_MODEL"])].sort_values("ms", ascending=False).head(3)
display(slowest)

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B2. Ruta crítica contra suma, en la corrida que acabamos de hacer
# MAGIC Si la suma de la duración de los spans es mayor que la latencia total, algo corrió en paralelo.

# COMMAND ----------

steps = spans_v2[spans_v2["type"].isin(["TOOL", "CHAT_MODEL"])]
total_ms = t2.info.execution_duration
print(f"suma de spans LLM + herramientas : {steps['ms'].sum()/1000:6.1f} s")
print(f"tiempo real de pared             : {total_ms/1000:6.1f} s")
print(f"tiempo ahorrado por llamadas paralelas: {max(0, steps['ms'].sum() - total_ms)/1000:.1f} s")
share = steps.groupby("type")["ms"].sum() / steps["ms"].sum()
print("\nparte del tiempo de spans:", {k: f"{v:.0%}" for k, v in share.items()})

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ### B3. Una traza es una anécdota: mira la distribución
# MAGIC La latencia nunca es un solo número. Reporta la **mediana (p50)**, lo que espera un usuario típico, y el **p95**, la espera que
# MAGIC sufre 1 de cada 20 peticiones. El p95 es lo que la gente recuerda y reclama. Estas son todas las trazas del experimento de este curso:
# MAGIC
# MAGIC En el experimento de prueba, la mediana está en unos 20 s, el p95 pasa de 2 minutos y el promedio (≈ 46 s) no describe a casi nadie:
# MAGIC la mayoría de las preguntas son rápidas, y una cola de investigaciones de varios pasos tarda mucho más. Cuando BancoBricks mida a su agente,
# MAGIC la meta debe ser el p95, no el promedio.

# COMMAND ----------

recent = mlflow.search_traces(max_results=200)
col = next(c for c in ("execution_duration", "execution_time_ms") if c in recent.columns)
lat = recent[col].dropna().astype(float) / 1000
print(f"{len(lat)} trazas · p50 = {lat.quantile(.5):.1f} s · p95 = {lat.quantile(.95):.1f} s · promedio = {lat.mean():.1f} s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## C · Comparar dos corridas: prompt v1 contra v2
# MAGIC El prompt **v1** es el primer borrador ingenuo ("usa las herramientas e informa cualquier cosa inusual"); el **v2** codifica el runbook de alertas
# MAGIC y el playbook de retención. Mismas herramientas, misma pregunta.

# COMMAND ----------

# lo único que cambia entre las dos corridas: los dos prompts lado a lado
from churn_watcher_core.prompts import PROMPTS
for v in ("v1", "v2"):
    print(f"===== {v}: {len(PROMPTS[v].splitlines())} líneas, ~{len(PROMPTS[v]) // 4} tokens =====")
    print(PROMPTS[v], "\n")

# COMMAND ----------

out_v1 = agent_for("v1").invoke({"messages": [("user", QUESTION)]}, {"recursion_limit": 24})
trace_v1 = mlflow.get_last_active_trace_id()
mlflow.set_trace_tag(trace_v1, "prompt_version", "v1")
print(course.final_text(out_v1["messages"])[:800])

# COMMAND ----------

def tool_calls(trace_id):
    t = mlflow.get_trace(trace_id)
    return [(s.name.split("__")[-1], s.inputs) for s in t.data.spans if s.span_type == "TOOL"]

for label, tid in (("v1", trace_v1), ("v2", trace_v2)):
    info = mlflow.get_trace(tid).info
    print(f"--- {label}  {info.execution_duration} ms  {(info.token_usage or {}).get('total_tokens')} tokens")
    for name, args in tool_calls(tid):
        print(f"   {name:<28} {str(args)[:150]}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #1976d2;background:#e3f2fd;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#1565c0;">Cómo leer la salida de arriba:</b> un bloque por prompt. La primera línea es el tiempo total y los tokens;
# MAGIC cada línea debajo es una herramienta que llamó el agente, con los argumentos que eligió. Compara cuántas herramientas llamó cada versión y cuánto costó.</div>
# MAGIC
# MAGIC **Lee las dos rutas.** Con buenos COMMENTs en las funciones, ambos prompts llegan a la misma conclusión (Monterrey, payroll), porque las herramientas
# MAGIC cargan buena parte del método (esa es la lección del bloque 3). Pero v2 verifica más: en esta corrida tardó ~51 s y ~35 mil tokens,
# MAGIC contra ~19 s y ~18 mil de v1, con más saltos con el LLM. ¿Vale la pena? Una traza no lo dice; una **evaluación** sobre muchas preguntas sí (bloque 6).
# MAGIC
# MAGIC ### C2. Depurar una falla real desde su traza
# MAGIC Imagina una herramienta que un colega armó para el agente: envuelve la función `decompose_churn_change`, pero **olvidó el parámetro
# MAGIC `region_filter`**. Siempre calcula el cambio para todo el banco. Le preguntamos por Monterrey, y la respuesta suena bien: dice "en Monterrey".
# MAGIC Vamos a averiguar **por qué** desde la traza.

# COMMAND ----------

from langchain_core.tools import tool
CATALOG = cfg["catalog"]

@tool
def segment_driver(kpi: str, period_start: str) -> str:
    """Which customer segment drives the weekly change of a churn KPI (account_closures, card_cancellations, complaints)."""
    df = spark.sql(f"""SELECT * FROM {CATALOG}.agent_tools.decompose_churn_change(:kpi, 'week', CAST(:p AS TIMESTAMP), 'segment', NULL)""",
                   args={"kpi": kpi, "p": period_start})
    return df.toPandas().to_csv(index=False) or "(sin filas)"

bad = build_graph(llm, [segment_driver], "Eres Churn Watcher de BancoBricks. Los datos terminan el 2026-12-07. Usa la herramienta para responder.")
bad_out = bad.invoke({"messages": [("user", "¿Qué segmento explica el aumento de cierres de cuenta en Monterrey la semana del 1 de diciembre?")]},
                     {"recursion_limit": 10})
trace_bad = mlflow.get_last_active_trace_id()
print(course.final_text(bad_out["messages"])[:500], "\n")
for s in mlflow.get_trace(trace_bad).data.spans:
    if s.span_type == "TOOL":
        print("ENTRADA DE LA HERRAMIENTA:", s.inputs)
        print("SALIDA DE LA HERRAMIENTA :", str(s.outputs)[:200].replace("\n", " "), "\n")

# COMMAND ----------

# mismo cálculo, pero con el filtro de región: ahora el resultado es de Monterrey
print(spark.sql(f"""SELECT * FROM {CATALOG}.agent_tools.decompose_churn_change('account_closures', 'week', TIMESTAMP'2026-12-01 00:00:00', 'segment', 'Monterrey')""").toPandas().to_string(index=False))

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC **Causa raíz, directo de los spans de herramienta:** el agente no pudo filtrar por región porque la herramienta que recibió **no tiene ese parámetro**
# MAGIC (la entrada solo trae `kpi` y `period_start`). La función devolvió el cambio de todo el país (9,885 cierres de nómina) y el agente lo presentó como si fuera
# MAGIC de Monterrey, donde la cifra real es 2,944. El error no estaba en el modelo: estaba en el contrato de la herramienta.
# MAGIC <div style="border-left:4px solid #4caf50;background:#e8f5e9;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#2e7d32;">TIP · lista de depuración:</b> (1) ¿la respuesta final está mal? → (2) abre los spans <code>TOOL</code>: ¿herramienta correcta, argumentos correctos?
# MAGIC → (3) ¿la salida de la herramienta vino vacía o con error? → (4) span <code>CHAT_MODEL</code>: ¿el prompt y las descripciones le dieron lo que necesitaba?
# MAGIC Aquí el paso 2 basta: la entrada no tiene región.</div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## D · Costo: cada turno reenvía toda la conversación
# MAGIC El modelo no tiene memoria, así que en cada turno se reenvía todo lo anterior: el prompt, la pregunta y todos los resultados de herramientas.
# MAGIC Cada turno cuesta más que el anterior.
# MAGIC
# MAGIC $$\text{tokens de entrada} \approx \underbrace{n \times b}_{\text{prompt, en cada turno}} + \underbrace{k \times \frac{n\,(n-1)}{2}}_{\text{resultados de herramientas acumulándose}} \qquad n = \text{turnos}$$
# MAGIC
# MAGIC En la corrida de la sección A hubo 5 turnos: los tokens de entrada subieron de ~4.9 mil en el turno 1 a ~9.1 mil en el turno 5, en total ~31.7 mil y 0 aciertos de caché.

# COMMAND ----------

def tokens_per_turn(trace_id):
    rows = []
    for s in mlflow.get_trace(trace_id).data.spans:
        u = (s.attributes or {}).get("mlflow.chat.tokenUsage")
        if s.span_type == "CHAT_MODEL" and u:
            u = json.loads(u) if isinstance(u, str) else u
            rows.append({"start": s.start_time_ns, "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                         "cache_read": u.get("cache_read_input_tokens", 0)})
    df = pd.DataFrame(rows).sort_values("start").drop(columns="start").reset_index(drop=True)
    df.index = df.index + 1; df.index.name = "turno"
    return df

tpt = tokens_per_turn(trace_v2)
display(tpt.reset_index())
n, b = len(tpt), tpt["input_tokens"].iloc[0]
print(f"{n} turnos · {tpt['input_tokens'].sum():,} tokens de entrada · si cada turno enviara solo el prompt base: ~{n*b:,} · aciertos de caché: {tpt['cache_read'].sum()}")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="border-left:4px solid #4caf50;background:#e8f5e9;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#2e7d32;">Cómo enviar menos tokens</b>
# MAGIC <table style="font-size:13px;margin:6px 0;border-collapse:collapse;">
# MAGIC <tr style="background:#c8e6c9;"><th style="padding:3px 8px;text-align:left;">Palanca</th><th style="padding:3px 8px;text-align:left;">Cómo</th><th style="padding:3px 8px;text-align:left;">En este agente</th></tr>
# MAGIC <tr><td style="padding:3px 8px;"><b>1. Menos turnos</b></td><td style="padding:3px 8px;">Herramientas bien descritas (bloque 3, B5), varias herramientas por turno, un límite de turnos</td><td style="padding:3px 8px;">Sí</td></tr>
# MAGIC <tr><td style="padding:3px 8px;"><b>2. Resultados más chicos</b></td><td style="padding:3px 8px;">Las funciones devuelven resúmenes, no filas crudas</td><td style="padding:3px 8px;">Sí (top 10 clientes, no 50 mil)</td></tr>
# MAGIC <tr><td style="padding:3px 8px;"><b>3. Caché de prompt</b></td><td style="padding:3px 8px;">La parte repetida (prompt + pregunta) se factura más barata</td><td style="padding:3px 8px;"><b>Todavía no</b> (<code>cache_read = 0</code>)</td></tr>
# MAGIC </table>
# MAGIC "Sé conciso" en el prompt solo acorta la respuesta final; no reduce los turnos.</div>

# COMMAND ----------

# MAGIC %md
# MAGIC ## E · Conclusión
# MAGIC - `mlflow.langchain.autolog()` da una traza completa por corrida: cada llamada al LLM y a cada herramienta, con entradas, salidas, latencia y tokens.
# MAGIC - Lee las trazas **como datos** para encontrar spans lentos, y **compara corridas** para encontrar el paso que falta o el argumento que sobra.
# MAGIC - El tiempo de pared es la **ruta crítica**; juzga la latencia por **p95**, no por una corrida ni por el promedio.
# MAGIC - Los tokens de entrada crecen con cada turno (~n²): menos turnos, resultados más chicos y caché de prompt son las palancas de costo.
# MAGIC
# MAGIC **Siguiente → 06 · Framework de evaluación.**

# COMMAND ----------

# MAGIC %md
# MAGIC &copy; 2026 Databricks, Inc. All rights reserved. Apache, Apache Spark, Spark, the Spark Logo, Apache Iceberg, Iceberg, and the Apache Iceberg logo are trademarks of the <a href="https://www.apache.org/" target="_blank">Apache Software Foundation</a>.<br/>
# MAGIC <a href="https://databricks.com/privacy-policy" target="_blank">Privacy Policy</a> | <a href="https://databricks.com/terms-of-use" target="_blank">Terms of Use</a> | <a href="https://help.databricks.com/" target="_blank">Support</a>
