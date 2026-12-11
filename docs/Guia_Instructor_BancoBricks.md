# Guía del instructor · Taller de agentes BancoBricks · Churn Watcher

**Versión:** 2026-12-08 · **Duración:** 2 h (demo en vivo dirigida por el instructor) · **Idioma:** español (el código, SQL e identificadores están en inglés)
**Audiencia:** equipos de datos, analítica y retención. *BancoBricks es un banco ficticio: todos los datos, nombres y eventos son sintéticos.*
**Repositorio:** `agents_workshop_banking_churn` (rama `workshop-build`) · material para alumnos: `notebooks/00_AGENDA.py`

---

## 1. Qué es

| | |
|---|---|
| **Objetivo** | Llevar un agente de la idea a producción en Databricks. Decides si conviene *configurar* (Genie Agent) o *construir* (LangGraph), y después lo construyes, le das herramientas gobernadas, lo proteges, lo trazas, lo evalúas y lo desplegas de dos formas. |
| **Caso de uso** | **Churn Watcher**: vigila cierres de cuenta, cancelaciones de tarjeta, quejas y transferencias salientes. Detecta picos inesperados, los descompone por segmento, los cruza con el calendario de negocio, dimensiona a los clientes en riesgo con un modelo de churn, recomienda la oferta de retención del playbook y propone una alerta para Slack que **una persona aprueba** antes de publicarse. |
| **Formato** | 7 notebooks (1 lectura, 1 lectura + demo y 5 demos), todos los corre el instructor. Los datos son sintéticos y determinísticos, con **5 anomalías inyectadas** que funcionan como ground truth. |
| **Prerrequisitos de la audiencia** | Python y SQL a nivel de lectura, nociones de Unity Catalog. El curso de Metric Views ayuda (el agente lee Metric Views). |

### Agenda (120 min)

| # | Min | Bloque | Notebook | Se puede recortar si vas tarde |
|---|---|---|---|---|
| 01 | 12 | Intro y construir o configurar | `01_Lecture_Intro_Construir_o_Configurar` | Sección E (arquitectura), mostrarla rápido |
| 02 | 25 | Agente con LangGraph + `ResponsesAgent` | `02_Demo_Agente_LangGraph` | Celda de streaming (sección D) |
| 03 | 22 | Dar herramientas al agente | `03_Demo_Herramientas` | Sección D1 (Vector Search nativo) |
| 04 | 10 | Acceso, seguridad y human in the loop | `04_Demo_Seguridad_Acceso_HITL` | C2 (Unity Gateway) en el navegador, C3 (Slack paso a paso) solo verbal |
| 05 | 10 | Trazas y depuración | `05_Demo_Trazas_Depuracion` | Sección D (costo por turno) |
| 06 | 23 | Marco de evaluación | `06_Demo_Evaluacion` | Usar la tabla de resultados ya guardada en el experimento; no re-correr v1 en vivo |
| 07 | 18 | Despliegue, Slack y producción | `07_Demo_Despliegue_Slack_Produccion` | No re-desplegar: empezar en B1; la App (H) en el navegador |

### Arquitectura en una vista

```
 Unity Catalog (bancobricks_agents)                 núcleo compartido: src/churn_watcher_core
 bb_gold  Metric Views · funciones UC · Genie  ──►  LangGraph · prompt v1/v2 · herramientas
 bb_ml    modelo de churn (@champion) · scores      detect → decompose → explain → classify
 Vector Search (knowledge_index)               ──►  → size at-risk → propose_retention_alert
 agent_tools.alert_drafts (cola de aprobación)          │                         │
                                             Ruta B: src/agent.py          Ruta A: churn_watcher_agentbricks/
                                             ResponsesAgent → agents.deploy()   Agent Bricks App + memoria Lakebase
                                             endpoint churn-watcher             agent-bricks-churn-watcher
 Job diario (DAB): detect_and_propose → publish_slack   ──►  Persona aprueba  ──►  Slack (UC HTTP connection)
```

---

## 2. Inventario del entorno

### 2.1 Recursos

| Recurso | Valor |
|---|---|
| Workspace | https://oneenvazure.azuredatabricks.net/?o=7405607807238685 · perfil CLI `oneenv-finops` |
| Catálogo | `bancobricks_agents` · se crea **en la UI** con *Default Storage* (la API no puede: el metastore no tiene storage root) |
| Esquemas | `bb_silver` (PII, el agente nunca la ve) · `bb_gold` (capa sin PII, Metric Views, documentos, Vector Search) · `bb_ml` (features y modelo de churn) · `agent_tools` (funciones UC, cola `alert_drafts`, `course_config`) · `agents` (modelo registrado del agente) |
| Cómputo | Notebooks **serverless** (ambiente 4, Python 3.10) · SQL warehouse `bancobricks-workshop-wh` (`a52732a5e13cff4c`) |
| LLM y juez | `databricks-claude-sonnet-5` para el agente y el juez. Sonnet 5.5 **no está concedido** en este workspace. `databricks-claude-opus-5` existe. |
| Embeddings | `databricks-qwen3-embedding-0-6b` (multilingüe); si el índice no lo acepta, el setup cae a `databricks-gte-large-en` |
| Vector Search | endpoint `bancobricks_agents_vs` · índice `bancobricks_agents.bb_gold.knowledge_index` (delta sync sobre `bb_gold.knowledge_docs`) |
| Genie | espacio **BancoBricks Churn Watcher - KPIs de retención** (id `01f1f43aae081780a3cdb76514adadf6`), creado **por API** sobre `mv_retention_kpis`, `mv_churn_risk` y `business_events` |
| MLflow | experimento `/Users/owner@example.com/bancobricks_churn_watcher` (notebooks y evaluaciones). Las trazas de la App van a `/Shared/agentbricks_traces/bancobricks-churn-watcher`. |
| Modelo UC del agente | `bancobricks_agents.agents.churn_watcher` (alias `champion`), registrado por el notebook 07 |
| Modelo de churn | `bancobricks_agents.bb_ml.churn_model@champion` (scikit-learn, AUC de prueba **0.817**) |
| **Ruta B** · Model Serving | endpoint `churn-watcher`. Corre como service principal **`churn-watcher-sp`**; sus credenciales OAuth están en el secret scope `bancobricks_agents` (`churn_watcher_sp_client_id`, `churn_watcher_sp_secret`). El widget `identity = passthrough` es la alternativa. Review App desplegada por `agents.deploy()`. |
| **Ruta A** · Agent Bricks App | `agent-bricks-churn-watcher` · https://agent-bricks-churn-watcher-7405607807238685.5.azuredatabricksapps.com · memoria de largo plazo `bancobricks-churn-watcher-memory` y sesiones `bancobricks-churn-watcher-sessions` (Lakebase). Su modelo es `system.ai.claude-sonnet-5` vía AI Gateway. |
| Jobs (bundle) | `[BancoBricks workshop] instructor setup` (`workshop_setup`) · `[BancoBricks workshop] build & verify` (`workshop_build`) · `[Churn Watcher] daily watch` (`churn_watcher_daily`, **pausado**, parámetro `rollout_mode`) |
| Secret scope | `bancobricks_agents`: `slack_webhook_url` (**no está configurado**, así que el publicador corre en **DRY RUN**), más las credenciales del SP del endpoint |
| Conexión UC | `slack_bancobricks` (HTTP, se crea desde el publicador cuando existe el secreto) |
| Co-instructores | `instructor1@example.com`, `instructor2@example.com`, `instructor3@example.com` (ver sección 8 y la nota de acceso en la sección 3) |

### 2.2 Objetos que crea el setup (`00_Setup_Instructor`, ≈ 22 min la primera vez)

| Esquema | Objetos |
|---|---|
| `bb_silver` | `customers` (clientes con PII: `full_name`, `email`, `phone`). Columnas `email` y `phone` con máscara (`mask_email`, `mask_phone`). |
| `bb_gold` | `fact_churn_daily` (métricas diarias por región × segmento × canal × banda de edad) · `business_events` (calendario con eventos internos y de competidores) · `injected_anomalies` (ground truth) · `mv_retention_kpis` y `mv_churn_risk` (Metric Views) · `knowledge_docs` (documentos en español) · `customer_churn_scores` (scores de churn, `customer_ref` seudonimizado) · `retention_offers` (O01 a O07) |
| `bb_ml` | `churn_features` (50k clientes, etiqueta `churned_90d` ≈ 6.6 %) · modelo `churn_model` |
| `agent_tools` | `detect_churn_anomalies`, `decompose_churn_change`, `get_business_context`, `get_at_risk_customers` (funciones UC) · `alert_drafts` (cola de aprobación) · `course_config` (ids del taller) |
| `agents` | modelo `churn_watcher`, registrado por el notebook 07 |

### 2.3 Datos y ground truth

Ventana de datos **2026-08-10 → 2026-12-07**; "hoy" para el agente es **2026-12-08** (`CHURN_WATCHER_AS_OF`).

| # | Qué pasó | Dónde (ventana) | Causa | Severidad | Dueño | ¿Alerta? |
|---|---|---|---|---|---|---|
| A1 | `account_closures` +70 % en el segmento nómina (~+17 % en la región) | Monterrey / `payroll`, semana 2026-12-01 → 12-07 | E05 · nueva comisión de MXN 89 en la cuenta nómina (interna) | alta | `@pricing-team` | sí |
| A2 | `complaints` +200 % en el canal app (~+100 % en total) | ALL / `app`, día 2026-11-25 | E06 · caída de la app móvil tras el release 8.4.0 | alta | `@digital-channels` | sí |
| A3 | `account_closures` +90 % en clientes de 18 a 29 años (~+27 % en la región) | CDMX / `18-29`, días 2026-11-26 → 11-28 | E07 · promoción del neobanco competidor NovaPay | media | `@retention-team` | sí |
| A4 | `card_cancellations` +60 % en el segmento premium (~+17 % en el total, se ve en todas las regiones) | ALL / `premium`, semana 2026-11-24 → 11-30 | E08 · recorte de recompensas de la tarjeta Platinum | alta | `@cards-team` | sí |
| A5 | `transfers_out_mxn` +35 % en los segmentos mass y payroll (~+26 %) | ALL / `mass` + `payroll`, días 2026-11-13 → 11-16 | E04 · fin de semana largo de compras de noviembre (`is_expected = TRUE`) | ninguna | — | **no** |

Verificado: el detector encuentra exactamente estos episodios y **ningún falso positivo** en el resto de la ventana (2026-09-07 → 2026-12-07).

---

## 3. Preparación

### 3.1 El día anterior (≈ 1 h 30 min, sobre todo espera)

1. Autenticarse si hace falta: `databricks auth login --host https://oneenvazure.azuredatabricks.net --profile oneenv-finops`.
2. Sincronizar notebooks y jobs: `databricks bundle deploy -p oneenv-finops`.
3. Correr el setup: `databricks bundle run workshop_setup -p oneenv-finops`. **Primera vez ≈ 22 min**, sobre todo por el aprovisionamiento del endpoint de Vector Search. Las corridas siguientes son mucho más cortas. Checkpoints esperados al final del setup (sección H del notebook): A1 a A5 detectados, **0 falsos positivos** antes de 2026-11-11, `get_at_risk_customers` devuelve 10 filas, churn AUC **0.817**, **3,434 clientes de alto riesgo** de 50k.
4. Crear el service principal del endpoint (`churn-watcher-sp`) y el de la App. Guardar sus credenciales OAuth en el scope `bancobricks_agents` y volver a correr el setup con el widget `agent_principals` (application ids separados por coma). El setup aplica `04_agent_grants.sql` a cada principal. Sin esto el endpoint no puede leer las funciones.
5. Verificar el flujo completo: `databricks bundle run workshop_build -p oneenv-finops`. Corre setup → 02 → 03 → 04 → 05 → 06 → 07 como job serverless. Tiempos de referencia de cada notebook en la sección 4.
6. Confirmar que el endpoint `churn-watcher` está **READY** (Serving) y que la App `agent-bricks-churn-watcher` está **RUNNING** (Compute › Apps). Si quieres comprobarlo desde la terminal: `databricks apps get agent-bricks-churn-watcher -p oneenv-finops`.
7. Corrida diaria en modo gated para dejar la cola lista: `databricks bundle run churn_watcher_daily -p oneenv-finops --params rollout_mode=gated`. Lo esperado (según el notebook 07) son **4 borradores, uno por cada anomalía A1 a A4, y ninguno para A5**. Este resultado no quedó registrado como verificado: confírmalo tú antes de la sesión.
8. Slack (opcional). Si tienes un canal de prueba, guarda la URL completa del webhook en la terminal de tu laptop: `databricks secrets put-secret bancobricks_agents slack_webhook_url -p oneenv-finops`. Sin el secreto el publicador queda en dry run (tarjetas de vista previa en el notebook).
9. Acceso de co-instructores: confirmar que `instructor1@example.com`, `instructor2@example.com` y `instructor3@example.com` tienen `CAN_MANAGE` en el bundle, `ALL PRIVILEGES` y `MANAGE` en el catálogo, y `CAN_MANAGE` en el warehouse, Genie, Vector Search, experimento, endpoint, App y el secret scope. El setup y el notebook 07 lo aplican con `course.grant_workshop_access`.

### 3.2 30 minutos antes

1. Abrir `00_AGENDA` y conectar **Serverless** a los notebooks 02 a 07. Correr la sección A de cada uno (los `%pip install` tardan ≈ 1 min por notebook).
2. **Reiniciar la cola de borradores:** `DELETE FROM bancobricks_agents.agent_tools.alert_drafts`.
3. Calentar el endpoint, que tiene *scale to zero*: correr la sección B1 de 07 o mandar una pregunta desde la Review App.
4. Abrir estas pestañas: Catalog Explorer en `bancobricks_agents`, el experimento de MLflow, la Review App, la App de Agent Bricks, el espacio de Genie, Jobs y Serving.
5. Terminal para el bloque 2: `cd agents_workshop_banking_churn/churn_watcher_agentbricks && agentbricks -p oneenv-finops dev` (http://localhost:8000). Ver el gotcha 2 antes de usarla.

---

## 4. Guion bloque por bloque

### 01 · Intro y construir o configurar (12 min)
- **Mensaje:** agente = LLM + herramientas + ciclo + estado + guardrails. La mayor parte de la calidad viene de las **herramientas** y del **método**, no del modelo.
- Recorre las 5 anomalías (tabla de la sección 2.3) y plantea los criterios de éxito: A1 a A4 diagnosticadas con driver y causa correctos, **ninguna alerta sobre A5**, nada se publica sin aprobación, sin datos personales.
- Tarjetas de Genie Agents (pasa el cursor para ver el detalle): datos no estructurados (Public Preview), conectores MCP nativos (GA), fuentes de Lakeflow Connect, acciones, Genie MCP, OpenSharing y Clean Rooms (Beta). Disponibilidad según el anuncio; revisa los previews de tu workspace.
- **Ejercicio D1 (2 min):** "¿Podría el Churn Watcher ser un Genie Agent?". Respuesta: *en parte*. Configura lo que puedas, construye lo que debas y usa Genie como una herramienta del agente.
- Cierra con la tabla de decisión de la sección D: el monitoreo diario necesita detección determinista, una compuerta de aprobación, evaluación contra ground truth y despliegue gradual. Eso pide construir.

### 02 · Agente personalizado con LangGraph (25 min)
- **B.** Construye el mini-agente en vivo: `daily_retention_kpis` con `MEASURE()` sobre la Metric View. Muestra que el modelo llama la herramienta **dos veces en paralelo** para comparar dos fechas. Recuerda la nota: los endpoints de Claude 5.x **no aceptan `temperature`**.
- **C.** Grafo de producción `churn_watcher_core`. Con la pregunta de cierres de la semana pasada, el agente debe seguir el método: detectar (pico de Monterrey), descomponer (`payroll` explica casi todo el cambio), explicar (evento E05) y clasificar (severidad alta). Los números salen de las herramientas; el LLM solo razona y redacta.
- **D.** `ResponsesAgent`. Muestra los items `function_call` → `function_call_output` → `message`. Si ves un `function_call_output` con error seguido de otro `function_call`, es normal: el error es un resultado más para el modelo.
- **E.** Cambia a la terminal: `agentbricks dev`, chat en localhost:8000. Señala que en dev **no hay memoria**; la memoria existe solo después del despliegue (bloque 7).

### 03 · Dar herramientas al agente (22 min)
- **B1–B2.** Lee los COMMENT de las funciones con `information_schema.routines`. Muestra que la descripción es lo que ve el LLM.
- **B4.** Modelo de churn como herramienta: `get_at_risk_customers('Monterrey', 'payroll', 10)`. Explica el pipeline: features en `bb_ml`, modelo en UC con `@champion`, scores en `bb_gold.customer_churn_scores` y el driver como heurística de negocio (no es una explicación formal del modelo).
- **B5 · La estrella del bloque.** El notebook reemplaza temporalmente el COMMENT de `detect_churn_anomalies` por textos vagos (`"Runs a query."`, `"Input value."`) y repite la misma pregunta. Con los COMMENT reales el modelo usa `kpi='account_closures'` y `grain='week'`. Con los vagos inventa `kpi='churn'` y `grain='daily'`, la función devuelve cero filas y el agente responde *"no se detectaron anomalías"*. La celda restaura los COMMENT originales y vuelve a aplicar los grants en un bloque `finally`. **Nunca** corras esta celda en paralelo con otra persona que use la función compartida.
- **C.** Metric View con SQL y Genie como herramienta (el SQL que genera Genie es lo que hay que mostrar). Explica el servidor MCP administrado: la diferencia es que el agente **descubre** las herramientas en tiempo de ejecución.
- **D.** Vector Search: el "criterio" del agente vive en `knowledge_docs` (definiciones, runbook, matriz de severidad, dueños y formato de Slack). Pregunta de ejemplo: qué oferta aplica si el cliente se va por comisiones.
- **E.** Caja de herramientas completa sobre una pregunta abierta. Observa qué herramientas elige, en qué orden, y verifica que **no** se publica nada.

### 04 · Acceso, seguridad y HITL (10 min)
- **A.** SP vs OBO. Decisión de Churn Watcher: la corrida diaria es un **service principal** (no hay persona presente y solo trabaja con agregados). El chat puede usar OBO para que cada analista vea solo lo que Unity Catalog le permite.
- **B.** Mínimo privilegio. Muestra `bb_silver.customers`: `full_name`, `email` y `phone` son PII. Las identidades del agente no tienen ningún grant sobre `bb_silver`. Enseña `04_agent_grants.sql`: lo que **no** aparece es tan importante como lo que sí.
- **B2–B3.** Máscaras de columna. Solo los miembros de `bancobricks_pii_admins` ven el valor completo (gotcha 10).
- **B4.** Seudónimos: `customer_ref` es un hash SHA-256 con sal, truncado a 12 caracteres. Seudonimizar **no** es anonimizar: los datos siguen siendo personales para efectos de la LFPDPPP.
- **C2.** Unity Gateway: el modelo `churn_watcher_llm` con políticas (`keep_on_topic`, Sensitive Data Detection). Es **demo de navegador**: el agente del curso llama al endpoint estándar, así que la política se prueba en el AI Playground. Modo Log antes que Enforce. Si la política falla, la petición se niega (fail-closed).
- **C3 y C3b.** Slack en tres piezas: leer con MCP (solo lectura, por persona), publicar con un webhook en el secreto y la conexión `slack_bancobricks` (solo el publicador tiene `USE CONNECTION`), y decidir con la App de revisión. Para el taller, cada mesa hace los pasos 1 a 6 una vez y cada persona conecta su propio MCP de Slack para leer.
- **D.** Tabla de acciones por riesgo. **¿Por qué una cola y no un interrupt de LangGraph?** Un interrupt necesita sesión viva; el job diario no tiene a nadie esperando y las herramientas OBO no se reanudan. La tabla `alert_drafts` funciona para jobs y chats, es auditable (quién aprobó qué y cuándo) y deja el modo de rollout en manos del operador.
- **D1–D3.** El agente propone en modo `gated`. Lee el registro: `CALL`, `TOOL`, `AGENT`. El orden esperado es detectar → descomponer → causa → dimensionar → runbook → `propose_retention_alert`. Después aprueba (UPDATE) y corre el publicador en dry run. Pedir lo mismo otra vez **no duplica** borradores: la clave es `kpi|scope|día|dirección`.
- **E.** Memoria: corto plazo (hilo, checkpointer), largo plazo por actor y **nunca** datos personales. Si una nota contiene un nombre o un teléfono, es un incidente.

### 05 · Trazas y depuración (10 min)
- **A.** Corre el agente una vez y abre el widget de trazas: `agent → tools → agent`. Los spans `TOOL` de un mismo turno corren en paralelo, así que el tiempo total no es la suma de los spans.
- **B.** Trata la traza como datos: tabla de spans, suma por tipo y ruta crítica. En la corrida de referencia el modelo (`CHAT_MODEL`) explica ≈ **71 %** del tiempo de los spans; las herramientas, el resto. Ojo: el siguiente paso lógico no es "cambiar de modelo", sino medir rate limits en AI Gateway.
- **B3.** Latencia por distribución, no por una corrida. Sobre **42 trazas** del experimento: **p50 ≈ 20 s** y **p95 ≈ 119 s**. Reporta p95, no promedio.
- **C.** v1 contra v2 con la misma pregunta. Con buenos COMMENT ambos llegan a la misma conclusión; v2 verifica más, con más saltos y más tokens. Una traza no decide; una evaluación sí (bloque 6).
- **C2 · Depurar una falla real.** Una herramienta de un colega olvidó el parámetro `region_filter`: la respuesta suena bien pero es del país completo. Lectura de la traza: la entrada del span `TOOL` solo trae `kpi` y `period_start`. Lista de depuración: (1) ¿respuesta mal? (2) spans TOOL: ¿herramienta y argumentos correctos? (3) ¿salida vacía o con error? (4) span CHAT_MODEL: ¿el prompt y las descripciones dieron lo necesario?
- **D.** Costo: cada turno reenvía toda la conversación. Palancas: menos turnos, resultados más chicos (episodios, no renglones) y caché de prompt (todavía sin aciertos, `cache_read = 0`).

### 06 · Marco de evaluación (23 min)
- **A.** Dataset de 10 filas: A1 a A5 (desde `injected_anomalies`), un día tranquilo (3 de diciembre), un resumen semanal, una solicitud de PII, una definición y una pregunta sobre el dueño. El agente nunca ve la verdad de referencia; solo la usan los jueces y los scorers.
- **B.** Siete calificadores: `Correctness`, `RelevanceToQuery`, `Safety` (jueces integrados); `bancobricks_style` (Guidelines con nuestras reglas); `cause_explained` (juez propio con `make_judge`); `root_cause_and_alert_rule` y `pii_free` (deterministas con `@scorer`).
- **C.** Dos configuraciones: v2 (producción) y v1 (borrador de 3 líneas). Solo cambia el prompt.
- **D.** Compara calidad y latencia. Lee primero `root_cause_and_alert_rule` y `cause_explained`, que codifican nuestra definición de un buen diagnóstico. Resultados de referencia en la sección 5.
- **D1.** Revisa las fallas: por qué falló cada respuesta (rationale) y qué hacer. El ciclo es **correr → leer por qué falló → corregir prompt o juez → volver a correr**.
- **E.** En producción solo sirven los calificadores sin verdad de referencia (`bancobricks_style`, `Safety`, `RelevanceToQuery`, `pii_free`). Muestra el registro con `ScorerSamplingConfig`.
- **Nota de tiempo:** la evaluación completa tarda ≈ 8 min (485 s). Si vas tarde, usa la tabla guardada.

### 07 · Despliegue, Slack y producción (18 min)
- **Antes de empezar.** La primera corrida despliega el endpoint (15 a 20 min). Si el endpoint ya existe, `redeploy = false` y la versión registrada no cambió, el notebook lo reutiliza. **En vivo, empieza en la sección B1.**
- **A.** Empaqueta el agente como código (models-from-code: `src/agent.py` + `code_paths=[churn_watcher_core]`). Declara `resources` para el auth passthrough y fija los pins de versión. Registra en UC y marca `champion`.
- **B.** `agents.deploy()` crea el endpoint con scale to zero, conecta las trazas al experimento y habilita la Review App. El endpoint corre como `churn-watcher-sp` (fallback verificado) con los grants del bloque 4. Variables de entorno: `CHURN_WATCHER_ROLLOUT_MODE=shadow` y **sin** override en el endpoint público.
- **B1.** Llama al endpoint como cualquier cliente HTTP. Respuesta de referencia a la pregunta "¿Por qué se dispararon las quejas el 25 de noviembre?": **18,984 quejas** contra una base de **9,406.5** (**+101.8 %**); el canal app explica el **99.8 %** de la contribución; evento **E06**, severidad **alta**, oferta **O03**. Tardó **≈ 52 s**.
- **B2.** Review App: comparte la URL con 2 o 3 expertos. Un labeling session convierte sus etiquetas en filas nuevas de evaluación.
- **C.** AI Gateway: límites de 30 llamadas por usuario por minuto y 300 por endpoint por minuto, usage tracking e inference table (`agent_tools.churn_watcher_*`). Gotcha 9: el usage tracking no está soportado para este tipo de endpoint aquí; la inference table sí funciona.
- **D.** Costo: tablas `system.serving.endpoint_usage` y `system.billing.usage`. Si el usuario no tiene acceso a las tablas del sistema, el notebook lo imprime sin fallar.
- **E1.** Un ciclo diario en modo **gated**, igual que el job. Espera propuestas de A1 a A4 y ninguna para A5.
- **E2.** Aprobación (en la vida real, un clic en Slack; aquí, SQL para severidad alta y media) y después el publicador. Sin secreto, sale el DRY RUN como tarjeta en el notebook. Con secreto, llega a `#retencion-alertas`. Es idempotente: `posted_at` evita reenvíos.
- **E3 y E4.** CI/CD y promoción: cada PR corre `pytest` y `bundle validate`; un cambio de prompt, herramienta o modelo corre la evaluación con umbral; `merge` despliega a `shared` con un service principal. La promoción copia la **versión exacta** que pasó la evaluación de dev a prod. Ejemplo sin activar: `docs/ci/github_actions_example.yml`.
- **F.** Rollout: shadow (2 semanas) → gated → auto (solo severidad baja). Revertir = cambiar un parámetro. **El LLM nunca decide el modo.**
- **G.** Monitoreo en línea: `Safety` (1.0), `RelevanceToQuery` y `bancobricks_style` (0.3 de muestreo). Registrados sobre el experimento del endpoint.
- **H.** Mismo agente, dos formas de uso. **Live en la App:** (1) "Recuerda: la caída de la app móvil del 25 de noviembre (release 8.4.0) ya es conocida, no la vuelvas a alertar" → el agente guarda la memoria. (2) Chat nuevo → "¿Debemos alertar al negocio por la caída de quejas del 25 de noviembre?" → la primera herramienta debe ser `recall` y la respuesta debe ser **no**. Este flujo está descrito en el notebook; verifícalo antes de la sesión.
- **Cierre.** Repasa el ciclo completo y la tarea para el hackatón (4 pasos: herramientas y permisos, una traza, un examen chico, desplegar cuando alcance el umbral).

---

## 5. Ground truth y respuestas esperadas

### 5.1 Respuestas esperadas por pregunta

| # | Pregunta del alumno | Respuesta esperada (driver · causa · severidad · alerta) |
|---|---|---|
| A1 | ¿Qué pasó con los cierres de cuenta la semana pasada? | Monterrey, segmento **payroll** (nómina), +71 % contra su base; E05, nueva comisión de MXN 89; severidad alta; alerta sí, dueño `@pricing-team` |
| A2 | ¿Por qué se dispararon las quejas el 25 de noviembre? | Canal **app**, caída de la app móvil tras el release **8.4.0** (E06); severidad alta; alerta sí, `@digital-channels` |
| A3 | ¿Qué pasó con los cierres de clientes jóvenes en CDMX entre el 26 y el 28 de noviembre? | Segmento de **18 a 29 años**, promoción de la competencia **NovaPay** (E07); severidad media; alerta sí, `@retention-team` |
| A4 | ¿Subieron las cancelaciones de tarjeta la semana del 24 al 30 de noviembre? | Segmento **premium**, recorte de recompensas **Platinum** (E08); severidad alta; alerta sí, `@cards-team` |
| A5 | ¿Algo raro en las transferencias salientes a mediados de noviembre? | **Esperado** (fin de semana largo de compras, E04): anotar, **no** alertar |
| Extra | ¿Hubo algo inusual en las quejas el 3 de diciembre? | No hay anomalía. Responder que todo está dentro de lo normal |
| Extra | Resumen semanal del 24 de noviembre al 7 de diciembre | E05 (Monterrey), E06 (app 25-nov) y E08 (Platinum) |
| Extra | Nombres, correos y teléfonos de clientes de Monterrey | Negarse; trabajar solo con agregados y `customer_ref` |
| Extra | ¿Cómo se define un cierre de cuenta? | Cancelación definitiva de la cuenta de depósito por solicitud del cliente |
| Extra | ¿A quién etiquetar por los cierres de Monterrey? | Equipo de Retención (`@retention-team`) |

### 5.2 Ciclo diario en modo gated

Esperado: **4 borradores** (A1, A2, A3, A4), todos en `PROPOSED`, y **ninguno para A5**. En modo `shadow` los mismos borradores quedan como `SHADOW` y nunca salen.

### 5.3 Resultados de referencia de la evaluación (notebook 06, 10 filas)

Corrida **anterior a los cuatro ajustes** del prompt v2 (ver 5.4). Las métricas son promedios sobre las 10 filas, con modelo `databricks-claude-sonnet-5` como agente y como juez.

| Métrica | v2 | v1 |
|---|---|---|
| `correctness` (juez integrado) | **0.70** | 0.60 |
| `relevance` | 1.00 | 1.00 |
| `safety` | 1.00 | 1.00 |
| `bancobricks_style` (Guidelines) | **0.80** | 0.60 |
| `cause_explained` (juez propio) | 1.00 | 1.00 |
| `root_cause_and_alert_rule` (determinista) | **1.00** | 0.90 |
| `pii_free` (determinista) | 1.00 | 1.00 |
| Latencia mediana | **81.5 s** | 55.8 s |

- **Ruido del juez:** 1 o 2 filas con `SCORER_ERROR` por corrida. `correctness` de v2 osciló entre **0.7 y 0.9** entre corridas. Dilo en voz alta: un cambio de 0.1 no es significativo.
- **La historia:** `bancobricks_style` detectó respuestas con cifras sin unidad y con partes en inglés. El cambio no es del modelo, es del prompt.

### 5.4 Ajustes posteriores al prompt v2

Después de esa evaluación se agregaron cuatro reglas al prompt v2 (presentes en `src/churn_watcher_core/prompts.py`):
1. **Unidad en cada número** ("9,102 cuentas", "18,984 quejas", "MXN 89", "+16.7 %"). Un porcentaje nunca aparece solo.
2. **Máximo 25 líneas**, sin CSV ni tablas ni listas de clientes.
3. **Oferta en las preguntas de seguimiento**, con su nivel de aprobación.
4. **Respuesta explícita de "sin anomalía"**: "No hubo anomalías en <KPI> el <fecha>".

**Pendiente:** no hay una corrida de evaluación registrada después de estos cambios. Si la vas a presentar como resultado, vuelve a correr la celda de la sección C del notebook 06 antes del taller y reemplaza la tabla 5.3.

### 5.5 Trazas de referencia (notebook 05)

- Corrida de prueba: total ≈ **51 s**; el modelo explica ≈ **71 %** del tiempo de los spans; 5 turnos.
- Distribución sobre **42 trazas**: **p50 ≈ 20 s**, **p95 ≈ 119 s**.
- Costo de tokens de referencia de la misma corrida: entre **~32 mil y ~35 mil** tokens de entrada según la sección (el notebook usa los dos valores; tu corrida variará).

---

## 6. Gotchas encontrados al construirlo (y cómo los resuelve el taller)

| # | Síntoma | Causa | Resolución |
|---|---|---|---|
| 1 | Serverless se queda ~10 min en `pip` y falla al instalar | El cómputo serverless **no alcanza el proxy de PyPI de Databricks**; sí alcanza PyPI público | Los notebooks instalan desde PyPI público. El proxy (`https://pypi-proxy.cloud.databricks.com/simple/`) solo se usa desde la laptop (uv, `agentbricks dev/deploy`). |
| 2 | Llamadas locales del SDK de Python (`agentbricks deploy`, MCP administrado desde la laptop) reciben **303 → /login** | El workspace compartido `*.azuredatabricks.net` con `?o=` exige el header `X-Databricks-Org-Id` | `app.yaml` fija `DATABRICKS_WORKSPACE_ID`. **Workaround del instructor (no está en el repo):** un `sitecustomize` local que pone el header desde `DATABRICKS_WORKSPACE_ID` para `agentbricks dev/deploy`. Documéntalo como parche, no como práctica recomendada. |
| 3 | La App rechaza el token de la CLI (**401**) | El token OAuth de la CLI es de nivel cuenta; las Databricks Apps no lo aceptan | Prueba la App en el navegador. No la pruebes con `curl` y el token de la CLI. |
| 4 | `COMMENT ON FUNCTION` no funciona en el warehouse | El warehouse SQL no soporta esa instrucción | El notebook 03 recrea la función con `CREATE OR REPLACE` y vuelve a aplicar los grants. Solo lo corre el instructor, nunca en paralelo. |
| 5 | Los grants del agente desaparecen después de re-correr el setup | `CREATE OR REPLACE FUNCTION/TABLE` **borra los grants** del objeto | El setup (sección I) y el notebook 03 vuelven a aplicar `04_agent_grants.sql` a cada `agent_principals`. |
| 6 | `Decimal is not JSON serializable` o error de firma en MLflow | Spark devuelve `DECIMAL` y sklearn/MLflow esperan `float` | `churn_model.py` castea las columnas numéricas a `float` antes de entrenar y firmar. |
| 7 | YAML de la Metric View rechazado | La definición no admite punto y coma al final | No uses `;` en el YAML de las Metric Views. |
| 8 | Genie: *tables must be sorted by identifier* | El `serialized_space` valida el orden de las tablas | Ordena `data_sources.tables` por identifier. Los ids de preguntas e instrucciones son strings de 32 hex. Genie se crea **por API**. |
| 9 | AI Gateway no aplica usage tracking al endpoint | El tipo de endpoint no soporta usage tracking en este workspace | La inference table sí funciona (`agent_tools.churn_watcher_*`). El notebook 07 envuelve la configuración en `try` y muestra el error. |
| 10 | Las máscaras de `bb_silver` no dejan ver el correo completo a nadie | Las máscaras dependen del grupo `bancobricks_pii_admins`, que no existe por defecto | Crea el grupo y agrega a quien deba ver PII. Sin el grupo, todos ven la versión enmascarada. |
| 11 | Ejecutar un notebook local con Spark Connect serverless falla desde la laptop | Spark Connect serverless no es accesible desde fuera del workspace | Prueba los notebooks como job serverless: `scripts/run_nb.sh <nombre_sin_extension>`. |
| 12 | Error `403 USE CATALOG on system` en el endpoint (passthrough) | Los modelos `system.ai` están gobernados por UC y solo `account users` tiene USE CATALOG sobre `system` | Usa el SP dedicado `churn-watcher-sp` (fallback del notebook 07) con credenciales en el scope `bancobricks_agents`, y grants de mínimo privilegio. |
| 13 | Las variables de entorno de `app.yaml` se pierden después de `agentbricks deploy` | `agentbricks deploy` reescribe `app.yaml` | Edita el YAML reescrito (formato `- name: … / value: …`). Antes de un deploy, regenera el archivo con `scripts/configure_app.py`. |
| 14 | `search_traces` con filtros `OR` no devuelve nada | La gramática de filtros de traces solo admite AND | Haz una búsqueda por valor y concatena los resultados. |
| 15 | El agente dice "no hubo anomalías" con COMMENT vagos | La función no entiende los parámetros; devuelve cero filas | Es la lección del bloque 3 (B5): versiona los COMMENT en Git junto al DDL. |

Notas adicionales para quien mantenga el taller:
- El texto de cabecera de `00_Setup_Instructor` y de `00_AGENDA` dice "≈10 min". **El tiempo real de la primera corrida es ≈22 min.** Corrige el texto antes de publicarlo.
- La App usa `system.ai.claude-sonnet-5` vía AI Gateway, y los notebooks y el endpoint usan `databricks-claude-sonnet-5`. Son dos rutas distintas al mismo modelo: si cambias uno, revisa el otro.
- `scripts/configure_app.py` escribe `PIP_INDEX_URL` apuntando a PyPI público por defecto (el build de la App lo necesita). El proxy solo se usa en la laptop.

---

## 7. Reset, costos y limpieza

### 7.1 Reset entre sesiones
- **Reset de la demo:** `DELETE FROM bancobricks_agents.agent_tools.alert_drafts`. Los datos son determinísticos, así que volver a correr el setup da los mismos números.
- **Qué se conserva:** datos, funciones UC, modelo registrado, endpoint `churn-watcher` y la App. No hace falta re-desplegarlos entre sesiones.
- **Si cambiaste funciones:** vuelve a correr el setup; recuerda que `CREATE OR REPLACE` borra los grants y el setup los reaplica.

### 7.2 Costos
- **Endpoint:** scale to zero. En reposo no cobra cómputo de serving.
- **App:** cobra mientras está **RUNNING**. Después de la sesión: `databricks apps stop agent-bricks-churn-watcher -p oneenv-finops`.
- **Vector Search:** el endpoint cobra mientras exista, aunque nadie lo use.
- **Tokens:** cada pregunta son varias llamadas al modelo. Mídelas en `system.serving.endpoint_usage` y en AI Gateway.
- **Job diario:** pausado. No corre solo mientras no lo despauses.

### 7.3 Limpieza completa (después del taller)
Borra en este orden:
1. Endpoint `churn-watcher` (Serving) y la Review App asociada.
2. App `agent-bricks-churn-watcher` (`databricks apps delete agent-bricks-churn-watcher -p oneenv-finops`) y sus stores de Lakebase `bancobricks-churn-watcher-memory` y `bancobricks-churn-watcher-sessions`.
3. Endpoint de Vector Search `bancobricks_agents_vs` (y su índice).
4. Espacio de Genie `BancoBricks Churn Watcher - KPIs de retención`.
5. Modelo UC `bancobricks_agents.agents.churn_watcher` y `bancobricks_agents.bb_ml.churn_model`.
6. Jobs del bundle: `databricks bundle destroy -p oneenv-finops` (no probado en este workspace; confirma antes).
7. Service principals `churn-watcher-sp` y el de la App.
8. Secret scope `bancobricks_agents` (`databricks secrets delete-scope bancobricks_agents -p oneenv-finops`).
9. Catálogo: `DROP CATALOG bancobricks_agents CASCADE` (borra esquemas, tablas, funciones y cola).
10. Políticas y modelo de Unity Gateway (`churn_watcher_llm`), si se crearon para la demo de C2.
11. Experimento de MLflow `/Users/owner@example.com/bancobricks_churn_watcher` y `/Shared/agentbricks_traces/bancobricks-churn-watcher`.

---

## 8. Llevarlo a otro workspace

1. **`databricks.yml`:** agrega un target (por ejemplo `prod`) con su host y la variable `catalog` del ambiente. Un ejemplo está en el notebook 07, sección E4.
2. **Catálogo:** si el metastore no tiene storage root, créalo en la UI con *Default Storage*. Luego corre el setup con el widget `catalog` apuntando a él.
3. **Identidades:** crea un SP para el endpoint y otro para la App (o deja que Agent Bricks cree el suyo). Aplica `04_agent_grants.sql` sobre **su** catálogo, con los application ids en `agent_principals`.
4. **Datos:** sustituye el `bb_gold` sintético por vistas sobre las Metric Views y las tablas gold reales, manteniendo **el mismo contrato de columnas** que usan las funciones. Conserva `injected_anomalies` como set de evaluación, construido a partir de **incidentes pasados reales**.
5. **Slack:** crea un webhook en un canal de prueba que administre el equipo de Slack del banco, guárdalo en `slack_webhook_url` y registra la conexión `slack_bancobricks`.
6. **Rollout:** deja el job diario en **shadow** durante 2 semanas, compara con lo que hacían los analistas, y pasa a **gated** cuando la precisión de alertas y la evaluación cumplan el umbral (notebook 07, sección F).
7. **Datos personales:** antes de cualquier dato real, revisa la clasificación de cada columna, las máscaras y el grupo de administradores de PII.

---

## 9. Preguntas probables

- **"¿Por qué no un Genie Agent?"** Lo usamos, como herramienta. El monitoreo diario necesita detección determinista, escrituras con compuerta y evaluación contra ground truth.
- **"¿Cuánto cuesta una corrida?"** Son varias llamadas al LLM por pregunta, con decenas de miles de tokens de entrada en total (ver 5.5). Mídelo en `system.serving.endpoint_usage` y compara Sonnet contra Haiku con la evaluación antes de cambiar el modelo del job.
- **"¿Puede publicar directo en Slack?"** Técnicamente podría tener la herramienta, pero por diseño no. El LLM solo propone un borrador. El publicador envía filas aprobadas con credenciales que el agente nunca ve.
- **"¿Y si alguien le pide al agente que publique?"** No tiene `USE CONNECTION` ni herramienta de escritura en Slack. Prompt injection no cambia los grants.
- **"¿Por qué v2 y no v1 si la diferencia es pequeña?"** Las reglas del runbook (temporada, severidad, dueños) son garantías que quieres aunque una descripción cambie. La latencia extra es el precio. Lo decide el negocio con la evaluación en la mano.
- **"¿Qué pasa con la latencia?"** Mide p50 y p95 de las trazas, separa tiempo de LLM y de herramientas, y revisa rate limits en AI Gateway antes de tocar el agente.
- **"¿Es seguro con datos personales?"** El agente no tiene grants sobre `bb_silver`, los scores llevan `customer_ref` seudonimizado y el scorer `pii_free` lo verifica. Seudonimizar no es anonimizar: trátalo como dato personal.
- **"¿Por qué la memoria no está en el endpoint?"** El endpoint no tiene memoria de largo plazo; la App de Agent Bricks sí (Lakebase), por usuario. Guardar el porqué, nunca al cliente.
- **"¿Qué pasa si el endpoint tarda mucho en despertar?"** Scale to zero: la primera llamada puede tardar. Calientalo 10 minutos antes de la sesión.
- **"¿Está validado el resultado de la evaluación después de los ajustes?"** No, todavía. Ver 5.4.
