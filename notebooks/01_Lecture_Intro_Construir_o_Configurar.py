# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(90deg,#0B2545 0%,#13315C 60%,#B23A20 100%);border-radius:10px;padding:22px 26px;color:#fff;font-family:system-ui,-apple-system,sans-serif;">
# MAGIC   <div style="font-size:12px;letter-spacing:2px;opacity:.85;">BANCOBRICKS × DATABRICKS · TALLER DE AGENTES · BLOQUE 1 DE 7 · 12 MIN</div>
# MAGIC   <div style="font-size:28px;font-weight:800;margin-top:6px;">Lectura · Introducción y construir o configurar</div>
# MAGIC   <div style="font-size:15px;opacity:.92;margin-top:6px;">Qué es un agente, el caso de uso Churn Watcher de BancoBricks, y cuándo basta un Genie Agent configurado frente a un agente personalizado con LangGraph</div>
# MAGIC </div>
# MAGIC
# MAGIC ## Objetivos de aprendizaje
# MAGIC 1. Definir un agente con precisión: **LLM + herramientas + ciclo + estado** (y lo que *no* es).
# MAGIC 2. Describir el caso de uso **Churn Watcher** y sus criterios de éxito.
# MAGIC 3. Conocer las capacidades actuales de los **Genie Agents** y decidir cuándo basta con *configurar* uno.
# MAGIC 4. Justificar cuándo hay que *construir* un agente personalizado con LangGraph, y cómo pueden trabajar juntos ambos enfoques.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## A · ¿Qué es un agente?
# MAGIC
# MAGIC <svg viewBox="0 0 820 210" width="820" role="img" aria-labelledby="t1 d1" style="font-family:system-ui,sans-serif">
# MAGIC   <title id="t1">De prompt a agente</title>
# MAGIC   <desc id="d1">Tres niveles: una llamada única al LLM, una cadena fija y un agente que decide en un ciclo qué herramienta usar</desc>
# MAGIC   <rect x="10" y="20" width="240" height="170" rx="12" fill="#f1f5f9" stroke="#94a3b8"/>
# MAGIC   <text x="130" y="48" text-anchor="middle" font-size="16" font-weight="700" fill="#1B3A4B">1 · Llamada al LLM</text>
# MAGIC   <text x="130" y="80" text-anchor="middle" font-size="13">prompt → respuesta</text>
# MAGIC   <text x="130" y="104" text-anchor="middle" font-size="12" fill="#555">sin datos, sin acciones</text>
# MAGIC   <text x="130" y="128" text-anchor="middle" font-size="12" fill="#555">"Resume este texto"</text>
# MAGIC   <rect x="290" y="20" width="240" height="170" rx="12" fill="#e8f0ec" stroke="#2E6B4F"/>
# MAGIC   <text x="410" y="48" text-anchor="middle" font-size="16" font-weight="700" fill="#2E6B4F">2 · Cadena / flujo</text>
# MAGIC   <text x="410" y="80" text-anchor="middle" font-size="13">pasos fijos que tú programas</text>
# MAGIC   <text x="410" y="104" text-anchor="middle" font-size="12" fill="#555">consulta → LLM → formato</text>
# MAGIC   <text x="410" y="128" text-anchor="middle" font-size="12" fill="#555">predecible, rígido</text>
# MAGIC   <rect x="570" y="20" width="240" height="170" rx="12" fill="#0B2545"/>
# MAGIC   <text x="690" y="48" text-anchor="middle" font-size="16" font-weight="700" fill="#fff">3 · Agente</text>
# MAGIC   <text x="690" y="80" text-anchor="middle" font-size="13" fill="#e2e8f0">el LLM decide la siguiente herramienta</text>
# MAGIC   <text x="690" y="104" text-anchor="middle" font-size="12" fill="#cbd5e1">itera hasta terminar · conserva estado</text>
# MAGIC   <text x="690" y="128" text-anchor="middle" font-size="12" fill="#cbd5e1">"¿Por qué subió el churn en noviembre?"</text>
# MAGIC   <text x="690" y="160" text-anchor="middle" font-size="12" fill="#86efac">herramientas = datos gobernados + acciones</text>
# MAGIC </svg>
# MAGIC
# MAGIC | Pieza | Pregunta que responde | En el Churn Watcher |
# MAGIC |---|---|---|
# MAGIC | **LLM** | cómo razonar y redactar | Claude Sonnet 5 en Databricks |
# MAGIC | **Herramientas** | qué puede *ver* y *hacer* | Funciones UC (detectar, descomponer, contexto de negocio, clientes en riesgo), Genie, Vector Search, `propose_retention_alert` |
# MAGIC | **Ciclo** | cuándo parar | LangGraph: llama herramientas hasta que la respuesta está fundamentada |
# MAGIC | **Estado / memoria** | qué recuerda | hilo de la conversación, excepciones ya conocidas (Lakebase) |
# MAGIC | **Guardrails** | qué nunca debe hacer | publicar sin aprobación, exponer datos personales, leer `bb_silver` |
# MAGIC
# MAGIC > **Idea clave:** la mayor parte de la calidad de un agente viene de sus **herramientas** y de su **método**, no del modelo.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## B · El caso de uso: Churn Watcher en BancoBricks
# MAGIC
# MAGIC > *Un agente que vigila todos los días la fuga de clientes (churn) y las métricas de retención: cierres de cuenta, cancelaciones de tarjeta,
# MAGIC > quejas y transferencias salientes. Detecta cambios inesperados, descompone el movimiento por segmento para encontrar la causa probable,
# MAGIC > lo cruza con el calendario de negocio, dimensiona a los clientes en riesgo con el modelo de ML, recomienda la oferta del playbook y
# MAGIC > propone una alerta a Slack que un humano aprueba antes de publicarla.*
# MAGIC
# MAGIC <svg viewBox="0 0 900 120" width="900" role="img" aria-labelledby="t2 d2" style="font-family:system-ui,sans-serif">
# MAGIC   <title id="t2">Método del Churn Watcher</title><desc id="d2">Cinco pasos: detectar, descomponer, explicar, dimensionar y publicar con aprobación humana</desc>
# MAGIC   <defs><marker id="ar01" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#0B2545"/></marker></defs>
# MAGIC   <g font-size="13" text-anchor="middle">
# MAGIC     <rect x="5" y="25" width="160" height="70" rx="10" fill="#0B2545"/><text x="85" y="53" fill="#fff" font-weight="700">1 · Detectar</text><text x="85" y="75" fill="#cbd5e1" font-size="11">z-score vs. 4 semanas</text>
# MAGIC     <rect x="185" y="25" width="160" height="70" rx="10" fill="#13315C"/><text x="265" y="53" fill="#fff" font-weight="700">2 · Descomponer</text><text x="265" y="75" fill="#cbd5e1" font-size="11">qué segmento lo explica</text>
# MAGIC     <rect x="365" y="25" width="160" height="70" rx="10" fill="#2E6B4F"/><text x="445" y="53" fill="#fff" font-weight="700">3 · Explicar</text><text x="445" y="75" fill="#d1fae5" font-size="11">calendario · esperado · severidad</text>
# MAGIC     <rect x="545" y="25" width="160" height="70" rx="10" fill="#3f7d5c"/><text x="625" y="53" fill="#fff" font-weight="700">4 · Dimensionar</text><text x="625" y="75" fill="#d1fae5" font-size="11">clientes en riesgo · oferta</text>
# MAGIC     <rect x="725" y="25" width="160" height="70" rx="10" fill="#B23A20"/><text x="805" y="53" fill="#fff" font-weight="700">5 · Publicar</text><text x="805" y="75" fill="#fef3c7" font-size="11">borrador → humano → Slack</text>
# MAGIC   </g>
# MAGIC   <g stroke="#0B2545" stroke-width="2" marker-end="url(#ar01)"><line x1="167" y1="60" x2="183" y2="60"/><line x1="347" y1="60" x2="363" y2="60"/><line x1="527" y1="60" x2="543" y2="60"/><line x1="707" y1="60" x2="723" y2="60"/></g>
# MAGIC </svg>
# MAGIC
# MAGIC **Los datos que usaremos** (sintéticos y determinísticos, creados en `00_Setup_Instructor`): cuatro meses de métricas diarias por región ×
# MAGIC segmento × canal × banda de edad, un calendario de negocio con eventos internos y de la competencia, scores de churn a 90 días para
# MAGIC 50 mil clientes, las ofertas del playbook de retención y **5 anomalías inyectadas** cuyo diagnóstico correcto conocemos:
# MAGIC
# MAGIC | # | Qué pasó | Respuesta correcta |
# MAGIC |---|---|---|
# MAGIC | A1 | Cierres de cuenta +70% en el segmento nómina de Monterrey (semana del 1 al 7 de diciembre; ~+17% en la región) | Nueva comisión de MXN 89 en la cuenta nómina (cambio interno) · **alta** · dueño: `pricing-team` |
# MAGIC | A2 | Quejas +200% en el canal app el 25 de noviembre (~+100% en total) | Caída de la app móvil tras el release 8.4.0 · **alta** · dueño: `digital-channels` |
# MAGIC | A3 | Cierres de cuenta +90% en CDMX, clientes de 18 a 29 años (26 al 28 de noviembre) | Promoción de un neobanco competidor (NovaPay) · **media** · dueño: `retention-team` |
# MAGIC | A4 | Cancelaciones de tarjeta +60% en el segmento premium (semana del 24 al 30 de noviembre; se ve en todas las regiones) | Recorte de recompensas de la tarjeta Platinum · **alta** · dueño: `cards-team` |
# MAGIC | A5 | Transferencias salientes +35% en los segmentos mass y payroll (13 al 16 de noviembre) | Fin de semana largo de compras de noviembre = **esperado**: anotar, **no alertar** |
# MAGIC
# MAGIC **Criterios de éxito:** encuentra A1 a A4 con el driver y la causa correctos, **no** alerta sobre A5, nunca publica sin aprobación,
# MAGIC no expone datos personales y cuesta por corrida.

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## C · Configurar primero: qué pueden hacer hoy los Genie Agents
# MAGIC Antes de escribir código, revisa si un **Genie Agent** ya cubre la necesidad. Sus capacidades más recientes
# MAGIC ([anuncio](https://www.databricks.com/blog/enterprise-context-action-genie-agents-now-analyze-more-data-sources-transform-your-work)):
# MAGIC
# MAGIC <style>
# MAGIC .gcard{display:inline-block;vertical-align:top;width:250px;min-height:150px;margin:6px;padding:12px 14px;border-radius:10px;border:1px solid #cbd5e1;background:#f8fafc;font-family:system-ui,sans-serif;font-size:13px;cursor:pointer}
# MAGIC .gcard h4{margin:0 0 6px 0;color:#0B2545;font-size:15px}.gcard .more{display:none;color:#334155;margin-top:6px}.gcard:hover .more{display:block}
# MAGIC .tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:8px;background:#dcfce7;color:#166534;margin-left:4px}
# MAGIC .tag.pp{background:#e0f2fe;color:#075985}.tag.beta{background:#fef3c7;color:#92400e}
# MAGIC </style>
# MAGIC <div>
# MAGIC  <div class="gcard"><h4>Datos no estructurados <span class="tag pp">Public Preview</span></h4>Busca en PDFs, documentos, presentaciones e imágenes de volúmenes de UC, con citas a nivel de página.
# MAGIC   <div class="more">Tablas <b>y</b> archivos en la misma conversación. Respeta los permisos de UC; indexación de búsqueda de contenido para volúmenes grandes.</div></div>
# MAGIC  <div class="gcard"><h4>Conectores MCP nativos <span class="tag">GA</span></h4>Slack, Google Drive, Calendar, Gmail, Glean, GitHub, Microsoft 365, Jira y Confluence.
# MAGIC   <div class="more">Contexto desde donde ocurre el trabajo. Gobernados por Unity Gateway; el autor restringe qué herramientas puede usar cada agente.</div></div>
# MAGIC  <div class="gcard"><h4>Fuentes de Lakeflow Connect</h4>Salesforce, Workday, SAP y Marketo ingeridos a UC y consultados como cualquier tabla gobernada.
# MAGIC   <div class="more">Los datos de las apps de negocio se cruzan con los KPIs de retención sin una integración aparte.</div></div>
# MAGIC  <div class="gcard"><h4>Acciones</h4>Publicar mensajes, crear tickets, actualizar registros.
# MAGIC   <div class="more">Restricción de herramientas por agente, por ejemplo Slack limitado a <i>publicar solo resúmenes</i>.</div></div>
# MAGIC  <div class="gcard"><h4>En todas partes</h4>APIs, apps personalizadas, flujos automatizados, Genie One y <b>Genie MCP</b>.
# MAGIC   <div class="more">Un espacio de Genie puede ser a su vez una herramienta de otro agente, que es exactamente como lo usa el Churn Watcher.</div></div>
# MAGIC  <div class="gcard"><h4>Compartir <span class="tag beta">Beta</span></h4>OpenSharing para Genie Agents y Genie Clean Rooms.
# MAGIC   <div class="more">Comparte un agente configurado entre cuentas con datos en vivo; los clean rooms ocultan los datos o la propiedad intelectual de fondo.</div></div>
# MAGIC </div>
# MAGIC <p style="font-size:12px;color:#64748b">Pasa el cursor sobre una tarjeta para ver el detalle. Disponibilidad según el anuncio; revisa los previews de tu workspace.</p>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## D · ¿Construir o configurar? La decisión
# MAGIC
# MAGIC | Requisito | Genie Agent (configurar) | Agente LangGraph (construir) |
# MAGIC |---|---|---|
# MAGIC | Preguntas ad hoc sobre tablas gobernadas o Metric Views | Sí, la mejor opción | Posible, con más trabajo |
# MAGIC | Respuestas desde documentos (runbooks, PDFs) | Sí, datos no estructurados | Sí, herramienta de Vector Search |
# MAGIC | Publicar en Slack o crear un ticket en Jira | Sí, acciones vía conectores | Sí, cualquier API, con tus reglas |
# MAGIC | **Método determinista** (detectar → descomponer → explicar → clasificar) en *cada* corrida | Parcial: son instrucciones, no garantías | Sí: herramientas y grafo que tú controlas |
# MAGIC | **Calendario desatendido** (sin nadie en el chat) | Parcial: vía workflows o API | Sí: job de Lakeflow + DAB |
# MAGIC | **Cola de aprobación**, modos de despliegue (shadow → gated → auto), idempotencia | No | Sí |
# MAGIC | **Evaluación contra ground truth** en cada cambio, CI/CD | Parcial: benchmarks | Sí: evaluación GenAI de MLflow y revisión de código |
# MAGIC | Estado propio, lógica de varios pasos, otros frameworks | No | Sí |
# MAGIC
# MAGIC <div style="border-left:4px solid #4caf50;background:#e8f5e9;padding:12px 16px;border-radius:4px;margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b style="color:#2e7d32;">Regla práctica:</b> empieza con un <b>Genie Agent</b> cuando el trabajo es "responde preguntas sobre nuestros datos y documentos, y quizá publica un resumen".
# MAGIC <b>Construye</b> cuando el agente debe seguir un método garantizado, correr sin supervisión, escribir con controles y evaluarse como software.
# MAGIC Y combínalos: el agente personalizado puede llamar a un espacio de Genie como herramienta.</div>
# MAGIC
# MAGIC ### D1. Ejercicio (2 min, en grupo): ¿podría el Churn Watcher ser un Genie Agent?
# MAGIC <details style="margin:8px 0;"><summary style="background:linear-gradient(135deg,#0B2545,#B23A20);color:white;padding:12px 18px;cursor:pointer;font-weight:700;border-radius:8px;">Respuesta</summary>
# MAGIC <div style="padding:12px 16px;background:#f5f7fa;border:1px solid #e0e4e8;border-radius:0 0 8px 8px;font-family:system-ui,sans-serif;font-size:14px;">
# MAGIC <b>Parcialmente.</b> La exploración libre ("cierres de cuenta en Monterrey por segmento la semana pasada") y un resumen en Slack son un gran Genie Agent.
# MAGIC Pero el monitoreo diario necesita <b>detección determinista</b> (el mismo z-score cada día), un paso de descomposición y explicación <b>garantizado</b>,
# MAGIC <b>evaluación contra anomalías conocidas</b> y un <b>despliegue gradual</b> con rastro de auditoría. Así que <b>construimos</b> el watcher con LangGraph y
# MAGIC <b>reutilizamos Genie como una de sus herramientas</b> (sobre MCP): configura lo que puedas, construye lo que debas.</div></details>

# COMMAND ----------

# Optional (2 min): the decision rule from section D as a tiny function. Pure Python, no dependencies.
def recommend_build_or_configure(**requirements) -> str:
    """Rule of thumb from section D: configure a Genie Agent unless a build requirement is present."""
    build_requirements = ["deterministic_method", "unattended", "approval_queue", "ci_evaluation", "custom_state"]
    triggered = [k for k in build_requirements if requirements.get(k)]
    if triggered:
        return "Construir con LangGraph · motivos: " + ", ".join(triggered)
    return "Configurar un Genie Agent"

# The Churn Watcher requirements
print(recommend_build_or_configure(deterministic_method=True, unattended=True, approval_queue=True, ci_evaluation=True))
# Try it: an ad hoc drill-down assistant for the retention team
print(recommend_build_or_configure(ad_hoc_questions=True))

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## E · Arquitectura de lo que construiremos hoy
# MAGIC
# MAGIC <svg viewBox="0 0 900 270" width="900" role="img" aria-labelledby="t3 d3" style="font-family:system-ui,sans-serif">
# MAGIC   <title id="t3">Arquitectura del Churn Watcher</title><desc id="d3">Núcleo LangGraph compartido por un endpoint de Model Serving y una Agent Bricks App; herramientas en Unity Catalog; Slack mediante borradores aprobados</desc>
# MAGIC   <rect x="10" y="10" width="320" height="250" rx="12" fill="#f1f5f9" stroke="#94a3b8"/><text x="170" y="34" text-anchor="middle" font-weight="700" fill="#0B2545">Unity Catalog (gobernado)</text>
# MAGIC   <g font-size="12"><rect x="25" y="48" width="290" height="34" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="70">bb_gold · Metric Views · calendario de negocio</text>
# MAGIC   <rect x="25" y="90" width="290" height="34" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="112">Funciones UC: detectar · descomponer · contexto</text>
# MAGIC   <rect x="25" y="132" width="290" height="34" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="154">bb_ml: scores de churn · clientes en riesgo</text>
# MAGIC   <rect x="25" y="174" width="290" height="34" rx="6" fill="#fff" stroke="#cbd5e1"/><text x="35" y="196">Genie space · Vector Search (documentos)</text>
# MAGIC   <rect x="25" y="216" width="290" height="34" rx="6" fill="#fff7ed" stroke="#f59e0b"/><text x="35" y="238">alert_drafts (cola de aprobación)</text></g>
# MAGIC   <rect x="380" y="70" width="210" height="130" rx="12" fill="#0B2545"/><text x="485" y="100" text-anchor="middle" fill="#fff" font-weight="700">churn_watcher_core</text>
# MAGIC   <text x="485" y="122" text-anchor="middle" fill="#cbd5e1" font-size="12">LangGraph StateGraph</text><text x="485" y="142" text-anchor="middle" fill="#cbd5e1" font-size="12">prompt v2 · herramientas · make_llm</text><text x="485" y="170" text-anchor="middle" fill="#86efac" font-size="12">trazas MLflow + evaluación</text>
# MAGIC   <rect x="630" y="20" width="260" height="100" rx="12" fill="#2E6B4F"/><text x="760" y="48" text-anchor="middle" fill="#fff" font-weight="700">Ruta B · Model Serving</text>
# MAGIC   <text x="760" y="70" text-anchor="middle" fill="#d1fae5" font-size="12">ResponsesAgent → agents.deploy()</text><text x="760" y="90" text-anchor="middle" fill="#d1fae5" font-size="12">Review App · AI Gateway · job DAB</text>
# MAGIC   <rect x="630" y="150" width="260" height="100" rx="12" fill="#13315C"/><text x="760" y="178" text-anchor="middle" fill="#fff" font-weight="700">Ruta A · Agent Bricks App</text>
# MAGIC   <text x="760" y="200" text-anchor="middle" fill="#dbeafe" font-size="12">agentbricks dev / deploy · chat UI</text><text x="760" y="220" text-anchor="middle" fill="#dbeafe" font-size="12">memoria: sesiones Lakebase + largo plazo</text>
# MAGIC   <g stroke="#0B2545" stroke-width="2"><line x1="330" y1="135" x2="380" y2="135"/><line x1="590" y1="110" x2="630" y2="70"/><line x1="590" y1="160" x2="630" y2="200"/></g>
# MAGIC </svg>
# MAGIC
# MAGIC | Bloque | Notebook |
# MAGIC |---|---|
# MAGIC | 2 · Agente personalizado con LangGraph + ResponsesAgent | [02 Demo]($./02_Demo_Agente_LangGraph) |
# MAGIC | 3 · Dar herramientas al agente | [03 Demo]($./03_Demo_Herramientas) |
# MAGIC | 4 · Acceso, seguridad y HITL | [04 Demo]($./04_Demo_Seguridad_Acceso_HITL) |
# MAGIC | 5 · Trazas y depuración | [05 Demo]($./05_Demo_Trazas_Depuracion) |
# MAGIC | 6 · Marco de evaluación | [06 Demo]($./06_Demo_Evaluacion) |
# MAGIC | 7 · Despliegue, Slack y producción | [07 Demo]($./07_Demo_Despliegue_Slack_Produccion) |

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC ## F · Conclusión
# MAGIC - Agente = LLM + herramientas + ciclo + estado + guardrails. La mayor parte de la calidad viene de las **herramientas** y del **método**, no del modelo.
# MAGIC - **Configura** (Genie Agents) cuando responde y resume; **construye** cuando debe ser determinista, desatendido, con compuertas y evaluado.
# MAGIC - El Churn Watcher está construido, y sigue usando Genie como herramienta.
# MAGIC
# MAGIC *BancoBricks es un banco ficticio. Todos los datos son sintéticos.*

# COMMAND ----------

# MAGIC %md
# MAGIC &copy; 2026 Databricks, Inc. All rights reserved. Apache, Apache Spark, Spark, the Spark Logo, Apache Iceberg, Iceberg, and the Apache Iceberg logo are trademarks of the <a href="https://www.apache.org/" target="_blank">Apache Software Foundation</a>.<br/>
# MAGIC <a href="https://databricks.com/privacy-policy" target="_blank">Privacy Policy</a> | <a href="https://databricks.com/terms-of-use" target="_blank">Terms of Use</a> | <a href="https://help.databricks.com/" target="_blank">Support</a>