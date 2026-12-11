-- BancoBricks · Churn Watcher · semantic layer (Metric Views for Genie), knowledge docs (Vector Search) and agent state tables.
-- Placeholders: {catalog}. Statements separated by "-- @@". Note: no semicolons inside the YAML.

CREATE OR REPLACE VIEW {catalog}.bb_gold.mv_retention_kpis
WITH METRICS LANGUAGE YAML
COMMENT 'Governed retention KPIs of BancoBricks (closures, card cancellations, complaints, transfers out, churn rate) by day, week, region, segment, channel and age band.'
AS $$
version: 1.1
source: {catalog}.bb_gold.fact_churn_daily
comment: Retention KPIs for BancoBricks. One row of the source = one day x region x segment x primary channel x age band.
dimensions:
  - name: event_date
    expr: event_date
    comment: Calendar date
  - name: event_week
    expr: DATE_TRUNC('WEEK', event_date)
    comment: ISO week start (Monday)
  - name: region
    expr: region
    comment: Region of the customer (CDMX, Monterrey, Guadalajara, Puebla, Merida)
  - name: segment
    expr: segment
    comment: Customer segment (mass, payroll, premium, pyme)
  - name: channel
    expr: channel
    comment: Primary channel of the customer (app, web, branch)
  - name: age_band
    expr: age_band
    comment: Age band (18-29, 30-44, 45-59, 60+)
measures:
  - name: account_closures
    expr: SUM(account_closures)
    comment: Accounts closed by customers (cuentas cerradas)
    synonyms: [closures, cancelaciones de cuenta, bajas, cierres de cuenta]
  - name: card_cancellations
    expr: SUM(card_cancellations)
    comment: Credit cards cancelled by customers
    synonyms: [cancelaciones de tarjeta, bajas de tarjeta]
  - name: complaints
    expr: SUM(complaints)
    comment: Complaints and claims received (quejas y reclamaciones)
    synonyms: [quejas, reclamaciones]
  - name: transfers_out_mxn
    expr: SUM(transfers_out_mxn)
    comment: MXN transferred out to other banks (SPEI)
    synonyms: [transferencias salientes, fuga de saldos]
  - name: new_accounts
    expr: SUM(new_accounts)
    comment: Accounts opened
    synonyms: [aperturas, cuentas nuevas]
  - name: active_customers
    expr: SUM(active_customers)
    comment: Active customer base (sum over days, use with closure_rate_bps)
  - name: closure_rate_bps
    expr: 10000.0 * SUM(account_closures) / SUM(active_customers)
    comment: Daily account closures per 10,000 active customers (basis points)
    synonyms: [churn rate, tasa de cancelacion]
$$
-- @@
CREATE OR REPLACE VIEW {catalog}.bb_gold.mv_churn_risk
WITH METRICS LANGUAGE YAML
COMMENT 'Churn risk of the scored customer panel (ML model bb_ml.churn_model) by region, segment, channel, age band, risk tier and main driver. Aggregated only, no customer identifiers.'
AS $$
version: 1.1
source: {catalog}.bb_gold.customer_churn_scores
comment: One row of the source = one scored customer (identified only by an anonymous hash, never exposed as a dimension).
dimensions:
  - name: region
    expr: region
    comment: Region of the customer
  - name: segment
    expr: segment
    comment: Customer segment (mass, payroll, premium, pyme)
  - name: channel
    expr: primary_channel
    comment: Primary channel (app, web, branch)
  - name: age_band
    expr: age_band
    comment: Age band (18-29, 30-44, 45-59, 60+)
  - name: risk_tier
    expr: risk_tier
    comment: Risk tier from the churn score (high, medium, low)
  - name: main_driver
    expr: main_driver
    comment: Main churn driver (fees, service_issues, competitor_rates, rewards, low_engagement)
measures:
  - name: customers_scored
    expr: COUNT(1)
    comment: Customers scored
  - name: avg_churn_score
    expr: AVG(churn_score)
    comment: Average churn probability (0-1)
  - name: high_risk_customers
    expr: SUM(CASE WHEN risk_tier = 'high' THEN 1 ELSE 0 END)
    comment: Customers in the high risk tier
  - name: high_risk_pct
    expr: 100.0 * SUM(CASE WHEN risk_tier = 'high' THEN 1 ELSE 0 END) / COUNT(1)
    comment: Percent of customers in the high risk tier
$$
-- @@
CREATE OR REPLACE TABLE {catalog}.bb_gold.knowledge_docs (
  doc_id   STRING NOT NULL,
  doc_type STRING COMMENT 'kpi_definition | runbook | policy | owners | style | playbook',
  title    STRING,
  content  STRING
)
COMMENT 'Knowledge base for the Churn Watcher agent (Spanish): KPI definitions, alerting runbook, severity matrix, owners, retention playbook, privacy policy and Slack style guide. Indexed in Vector Search.'
TBLPROPERTIES (delta.enableChangeDataFeed = true)
-- @@
INSERT INTO {catalog}.bb_gold.knowledge_docs VALUES
('D01', 'kpi_definition', 'Cierres de cuenta (account_closures)',
 'Un cierre de cuenta es la cancelación definitiva de la cuenta de depósito por solicitud del cliente (sucursal, app o portabilidad de nómina a otro banco). Es el KPI principal de churn de BancoBricks. Se reporta por día, región, segmento (mass, payroll, premium, pyme), canal principal y rango de edad. Fuente: bb_gold.fact_churn_daily y la metric view bb_gold.mv_retention_kpis (medida account_closures y closure_rate_bps). Los fines de semana hay menos cierres porque las sucursales cierran. Dueño: Equipo de Retención (@retention-team).'),
('D02', 'kpi_definition', 'Cancelaciones de tarjeta (card_cancellations)',
 'Tarjetas de crédito canceladas por el cliente. Es muy sensible a cambios en el programa de recompensas, anualidades y tasas. El segmento premium concentra cerca de un tercio de las cancelaciones aunque es solo el 12% de la base. Dueño: Equipo de Tarjetas (@cards-team).'),
('D03', 'kpi_definition', 'Quejas y reclamaciones (complaints)',
 'Quejas y reclamaciones recibidas por cualquier canal (app, call center, sucursal, CONDUSEF). Un pico de quejas suele adelantarse a un pico de cierres de cuenta entre 1 y 4 semanas. Si el pico se concentra en clientes cuyo canal principal es app, revisar incidentes de la app. Dueño: Canales Digitales (@digital-channels) para app y web, Experiencia del Cliente (@cx-team) para sucursal.'),
('D04', 'kpi_definition', 'Transferencias salientes (transfers_out_mxn)',
 'Monto en MXN transferido por SPEI a cuentas de otros bancos. Una subida sostenida sin evento estacional puede indicar fuga de saldos hacia la competencia (neobancos con tasas altas). Sube de forma esperada en temporadas de compras, quincenas y pago de aguinaldo. Dueño: Equipo de Retención (@retention-team).'),
('D05', 'runbook', 'Runbook de alertas: cuándo alertar',
 'Alertar cuando un KPI se mueve con |z| >= 3 contra el mismo día de las 4 semanas previas Y el movimiento no está explicado por un evento esperado. Siempre: (1) descomponer el cambio por segmento, canal y rango de edad para encontrar el driver, (2) revisar el calendario de negocio, (3) cuantificar el impacto en términos absolutos (cuentas, tarjetas, quejas o MXN), (4) dimensionar a los clientes en riesgo con get_at_risk_customers y proponer la oferta de retención del playbook. Si el movimiento está totalmente explicado por un evento con is_expected = true (temporada de compras, fin de semana largo, aguinaldo, días festivos) NO alertar: solo anotarlo en el resumen diario.'),
('D06', 'runbook', 'Matriz de severidad',
 'high: aumento de cierres de cuenta, cancelaciones de tarjeta o quejas con causa interna (cambio de comisiones, cambio de producto, caída de la app) o sin explicación, o cualquier cambio mayor a 30% en un segmento. medium: aumento explicado por una acción de un competidor o por una campaña; el equipo de Retención debe saberlo y activar ofertas. low: movimiento explicado por un evento macro (por ejemplo una decisión de tasas de Banxico). none: estacionalidad esperada, no publicar. Las alertas high deben etiquetar al equipo dueño y proponer un siguiente paso concreto.'),
('D07', 'owners', 'Dueños de KPIs e incidentes',
 'Cierres de cuenta y retención: Equipo de Retención (@retention-team). Comisiones y precios: Equipo de Pricing (@pricing-team). Tarjetas de crédito y recompensas: Equipo de Tarjetas (@cards-team). App, web e incidentes digitales: Canales Digitales (@digital-channels). Sucursales y call center: Experiencia del Cliente (@cx-team). Calidad de datos: Equipo de Datos (@data-team).'),
('D08', 'policy', 'Política de datos y privacidad para respuestas del agente',
 'Las respuestas del agente y los mensajes de Slack solo pueden contener métricas agregadas y referencias anónimas de cliente (customer_ref). Nunca incluir nombres, correos, teléfonos, RFC, CURP, números de cuenta o de tarjeta, ni ningún dato personal (Ley Federal de Protección de Datos Personales). No exponer cifras internas de margen o rentabilidad en canales de negocio. Redondear montos (por ejemplo MXN 12.4 M) y porcentajes a un decimal.'),
('D09', 'style', 'Formato de historia de Slack para el canal de negocio',
 'Cada historia de Slack tiene: un titular de una línea con emoji por severidad (high :rotating_light:, medium :large_orange_circle:, low :information_source:), qué cambió (KPI, alcance, periodo, real vs base, % de cambio), la causa probable con evidencia (segmento driver y su contribución, evento relacionado), el impacto en términos absolutos, clientes en riesgo y la oferta de retención recomendada, el equipo a etiquetar y un siguiente paso. Máximo 8 líneas. Escribir en español.'),
('D10', 'playbook', 'Playbook de retención: qué ofrecer según el driver',
 'Driver fees (comisiones): ofrecer exención de comisión (O01 nómina 6 meses, O02 masivo 3 meses, O06 PyME). Driver service_issues (fallas de servicio): llamada proactiva de recuperación con crédito de MXN 150 (O03). Driver competitor_rates (tasas de la competencia): Bricks Ahorro+ al 12% por 6 meses (O04, requiere gerente de retención). Driver rewards (recompensas): exención de anualidad Platino y mantener 1.5x puntos (O05, requiere gerente). Driver low_engagement: onboarding digital con cashback (O07). El agente solo RECOMIENDA ofertas; toda acción la aprueba una persona. Ofertas con costo mayor a MXN 1,000 por cliente requieren al gerente de retención.'),
('D11', 'runbook', 'Errores comunes al leer KPIs de churn',
 'Estacionalidad dentro de la base: si las 4 semanas previas incluyen un evento excepcional (temporada de compras de noviembre) la base se infla y los cambios posteriores se ven más pequeños. Los cierres de cuenta reaccionan con retraso a la causa real: buscar eventos de precio, producto o servicio en los días y semanas previos. Las comparaciones semanales usan bloques de 7 días que terminan en la fecha de análisis. Un pico regional que aparece en todas las regiones al mismo tiempo suele ser nacional: analizar el alcance total.')
-- @@
CREATE OR REPLACE TABLE {catalog}.agent_tools.alert_drafts (
  alert_key          STRING    NOT NULL COMMENT 'Idempotency key: kpi|scope|date|direction (one story per KPI, scope, day and direction)',
  created_at         TIMESTAMP COMMENT 'When the agent proposed the alert',
  kpi                STRING,
  scope              STRING,
  period_start       TIMESTAMP,
  severity           STRING    COMMENT 'high | medium | low',
  title              STRING,
  body               STRING    COMMENT 'Slack message (mrkdwn)',
  retention_actions  STRING    COMMENT 'JSON: recommended retention offers and the size of the at-risk population',
  evidence           STRING    COMMENT 'JSON with the numbers used by the agent',
  status             STRING    COMMENT 'PROPOSED | APPROVED | REJECTED | POSTED | SHADOW',
  rollout_mode       STRING    COMMENT 'shadow | gated | auto',
  proposed_by        STRING    COMMENT 'Agent name and version',
  reviewed_by        STRING,
  reviewed_at        TIMESTAMP,
  posted_at          TIMESTAMP,
  run_id             STRING    COMMENT 'Job run or trace id'
) COMMENT 'Approval queue between the Churn Watcher agent and Slack. The agent can only INSERT proposals; a human approves; the publisher job posts APPROVED rows.'
TBLPROPERTIES (delta.enableChangeDataFeed = true)
