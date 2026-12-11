-- BancoBricks · Churn Watcher workshop · synthetic data (deterministic: xxhash64, no rand()).
-- Placeholders: {catalog}. Statements are separated by lines containing only "-- @@".
-- Window: 2026-08-10 -> 2026-12-07 (120 days). "Today" for the workshop = 2026-12-08.
-- BancoBricks is a FICTIONAL bank. Every name, number and event below is synthetic.
--
-- Injected anomalies (ground truth in bb_gold.injected_anomalies):
--   A1 account_closures   spike  Monterrey / payroll        week 2026-12-01 -> 12-07  (new payroll-account fee, internal)
--   A2 complaints         spike  ALL / channel app          day  2026-11-25           (mobile app outage, internal)
--   A3 account_closures   spike  CDMX / age 18-29           days 2026-11-26 -> 11-28  (competitor neobank promo, external)
--   A4 card_cancellations spike  ALL / premium              week 2026-11-24 -> 11-30  (Platinum rewards cut, internal)
--   A5 transfers_out_mxn  spike  ALL / mass+payroll         days 2026-11-13 -> 11-16  (November shopping long weekend: EXPECTED, must NOT alert)

CREATE SCHEMA IF NOT EXISTS {catalog}.bb_silver COMMENT 'Customer-level data WITH PII (synthetic). Agents never get access to this schema.'
-- @@
CREATE SCHEMA IF NOT EXISTS {catalog}.bb_gold COMMENT 'Curated, PII-free layer for the Churn Watcher agent: daily churn KPIs, events, churn scores, knowledge docs'
-- @@
CREATE SCHEMA IF NOT EXISTS {catalog}.bb_ml COMMENT 'Churn model features and the registered churn model'
-- @@
CREATE SCHEMA IF NOT EXISTS {catalog}.agent_tools COMMENT 'Governed tools (UC functions) and state tables for the Churn Watcher agent'
-- @@
CREATE SCHEMA IF NOT EXISTS {catalog}.agents COMMENT 'Registered agent models (kept apart from agent_tools: MCP and SHOW FUNCTIONS list models in a schema as functions)'
-- @@
CREATE OR REPLACE TABLE {catalog}.bb_gold.fact_churn_daily
COMMENT 'Daily retention KPIs of BancoBricks by region, customer segment, primary channel and age band: active customers, new accounts, account closures, card cancellations, complaints and transfers out to other banks (MXN). Synthetic, deterministic.'
AS
WITH days AS (
  SELECT explode(sequence(DATE'2026-08-10', DATE'2026-12-07', INTERVAL 1 DAY)) AS event_date
),
r AS (SELECT * FROM VALUES ('CDMX', 0.34), ('Monterrey', 0.20), ('Guadalajara', 0.18), ('Puebla', 0.16), ('Merida', 0.12)
      AS r(region, w_region)),
--                       segment    active  new    closures cards  complaints transfers
s AS (SELECT * FROM VALUES ('mass',    0.50, 0.55, 0.52,    0.40,  0.48,      0.38),
                           ('payroll', 0.30, 0.30, 0.22,    0.25,  0.28,      0.34),
                           ('premium', 0.12, 0.07, 0.10,    0.27,  0.14,      0.20),
                           ('pyme',    0.08, 0.08, 0.16,    0.08,  0.10,      0.08)
      AS s(segment, ws_active, ws_new, ws_close, ws_card, ws_compl, ws_transf)),
a AS (SELECT * FROM VALUES ('18-29', 0.22, 0.38, 0.30), ('30-44', 0.33, 0.34, 0.31),
                           ('45-59', 0.27, 0.19, 0.23), ('60+',   0.18, 0.09, 0.16)
      AS a(age_band, wa_active, wa_new, wa_close)),
c AS (SELECT * FROM VALUES ('app'), ('web'), ('branch') AS c(channel)),
grid AS (
  SELECT d.event_date, r.region, s.segment, c.channel, a.age_band,
         r.w_region, s.*, a.wa_active, a.wa_new, a.wa_close,
         CASE a.age_band
           WHEN '18-29' THEN CASE c.channel WHEN 'app' THEN 0.75 WHEN 'web' THEN 0.15 ELSE 0.10 END
           WHEN '30-44' THEN CASE c.channel WHEN 'app' THEN 0.60 WHEN 'web' THEN 0.25 ELSE 0.15 END
           WHEN '45-59' THEN CASE c.channel WHEN 'app' THEN 0.40 WHEN 'web' THEN 0.30 ELSE 0.30 END
           ELSE              CASE c.channel WHEN 'app' THEN 0.20 WHEN 'web' THEN 0.25 ELSE 0.55 END
         END AS w_channel,
         dayofweek(d.event_date) AS dow,
         (1 + 0.0005 * datediff(d.event_date, DATE'2026-08-10')) AS trend,
         -- national holidays: slightly lower activity (well inside normal noise, never an anomaly)
         CASE WHEN d.event_date IN (DATE'2026-09-16', DATE'2026-11-02') THEN 0.96 ELSE 1.0 END AS holiday
  FROM days d CROSS JOIN r CROSS JOIN s CROSS JOIN c CROSS JOIN a
),
noisy AS (
  SELECT *,
         0.94 + 0.12 * (pmod(xxhash64(CAST(event_date AS STRING), region, segment, channel, age_band, 'new'), 1000000) / 1000000.0) AS n_new,
         0.94 + 0.12 * (pmod(xxhash64(CAST(event_date AS STRING), region, segment, channel, age_band, 'close'), 1000000) / 1000000.0) AS n_close,
         0.94 + 0.12 * (pmod(xxhash64(CAST(event_date AS STRING), region, segment, channel, age_band, 'card'), 1000000) / 1000000.0) AS n_card,
         0.94 + 0.12 * (pmod(xxhash64(CAST(event_date AS STRING), region, segment, channel, age_band, 'compl'), 1000000) / 1000000.0) AS n_compl,
         0.94 + 0.12 * (pmod(xxhash64(CAST(event_date AS STRING), region, segment, channel, age_band, 'transf'), 1000000) / 1000000.0) AS n_transf
  FROM grid
)
SELECT event_date, region, segment, channel, age_band,
       CAST(ROUND(12000000.0 * w_region * ws_active * wa_active * w_channel * (1 + 0.0002 * datediff(event_date, DATE'2026-08-10'))) AS BIGINT)
         AS active_customers,
       CAST(ROUND(7000.0 * w_region * ws_new * wa_new * w_channel * trend * holiday * n_new
         * CASE dow WHEN 1 THEN 0.55 WHEN 7 THEN 0.65 ELSE 1.0 END) AS BIGINT) AS new_accounts,
       CAST(ROUND(6000.0 * w_region * ws_close * wa_close * w_channel * trend * holiday * n_close
         * CASE dow WHEN 1 THEN 0.50 WHEN 7 THEN 0.70 ELSE 1.0 END
         -- A1: new monthly fee on payroll accounts in Monterrey (from 2026-12-01)
         * CASE WHEN region = 'Monterrey' AND segment = 'payroll' AND event_date BETWEEN DATE'2026-12-01' AND DATE'2026-12-07' THEN 1.70 ELSE 1.0 END
         -- A3: competitor neobank promo hits young customers in CDMX (3 days)
         * CASE WHEN region = 'CDMX' AND age_band = '18-29' AND event_date BETWEEN DATE'2026-11-26' AND DATE'2026-11-28' THEN 1.90 ELSE 1.0 END
       ) AS BIGINT) AS account_closures,
       CAST(ROUND(3500.0 * w_region * ws_card * wa_active * w_channel * trend * holiday * n_card
         * CASE dow WHEN 1 THEN 0.60 WHEN 7 THEN 0.75 ELSE 1.0 END
         -- A4: Platinum rewards cut -> premium customers cancel cards during the no-fee cancellation week
         * CASE WHEN segment = 'premium' AND event_date BETWEEN DATE'2026-11-24' AND DATE'2026-11-30' THEN 1.60 ELSE 1.0 END
       ) AS BIGINT) AS card_cancellations,
       CAST(ROUND(9000.0 * w_region * ws_compl * wa_active * w_channel * trend * holiday * n_compl
         * CASE dow WHEN 1 THEN 0.55 WHEN 7 THEN 0.65 ELSE 1.0 END
         -- A2: mobile app outage (transfers and login failing) -> complaints from app users triple
         * CASE WHEN channel = 'app' AND event_date = DATE'2026-11-25' THEN 3.0 ELSE 1.0 END
       ) AS BIGINT) AS complaints,
       ROUND(4500000000.0 * w_region * ws_transf * wa_active * w_channel * trend * holiday * n_transf
         * CASE dow WHEN 1 THEN 0.50 WHEN 7 THEN 0.60 ELSE 1.0 END
         -- A5: November shopping long weekend (EXPECTED seasonality)
         * CASE WHEN segment IN ('mass', 'payroll') AND event_date BETWEEN DATE'2026-11-13' AND DATE'2026-11-16' THEN 1.35 ELSE 1.0 END
       , 2) AS transfers_out_mxn
FROM noisy
-- @@
CREATE OR REPLACE TABLE {catalog}.bb_gold.business_events (
  event_id     STRING    COMMENT 'Event identifier',
  start_ts     TIMESTAMP COMMENT 'Event start',
  end_ts       TIMESTAMP COMMENT 'Event end',
  event_type   STRING    COMMENT 'seasonal | pricing | product | outage | competitor | holiday | macro | campaign',
  region       STRING    COMMENT 'CDMX, Monterrey, Guadalajara, Puebla, Merida or ALL',
  segment      STRING    COMMENT 'Affected customer segment (mass, payroll, premium, pyme) or ALL',
  title        STRING    COMMENT 'Short title',
  description  STRING    COMMENT 'What happened and the expected business impact',
  is_expected  BOOLEAN   COMMENT 'TRUE when the business considers the KPI movement normal (do not alert, annotate only)'
) COMMENT 'BancoBricks business calendar: pricing changes, product changes, outages, competitor moves, holidays and seasonality.'
-- @@
INSERT INTO {catalog}.bb_gold.business_events VALUES
  ('E01', TIMESTAMP'2026-09-16 00:00:00', TIMESTAMP'2026-09-16 23:59:59', 'holiday',    'ALL',       'ALL',     'Dia de la Independencia', 'National holiday. Slightly lower branch and transfer activity is normal.', true),
  ('E02', TIMESTAMP'2026-10-29 18:00:00', TIMESTAMP'2026-10-29 20:00:00', 'macro',      'ALL',       'ALL',     'Banxico rate decision (-25 bps)', 'Central bank cuts the reference rate. Deposit yields are expected to fall slowly over the next months.', true),
  ('E03', TIMESTAMP'2026-11-02 00:00:00', TIMESTAMP'2026-11-02 23:59:59', 'holiday',    'ALL',       'ALL',     'Dia de Muertos', 'Holiday. Slightly lower activity is normal.', true),
  ('E04', TIMESTAMP'2026-11-13 00:00:00', TIMESTAMP'2026-11-16 23:59:59', 'seasonal',   'ALL',       'mass,payroll', 'November shopping long weekend', 'Annual national shopping season over the long weekend (Fri-Mon). Transfers out and card spend of mass and payroll customers are expected to rise 25-40%. Business rule: annotate, do NOT alert.', true),
  ('E05', TIMESTAMP'2026-12-01 00:00:00', TIMESTAMP'2026-12-31 23:59:59', 'pricing',    'Monterrey', 'payroll', 'New monthly fee on payroll accounts (Monterrey pilot)', 'Pricing pilot: payroll accounts in Monterrey without a minimum balance pay a MXN 89 monthly fee starting December. The pricing team expected limited attrition; Retention must monitor payroll closures.', false),
  ('E06', TIMESTAMP'2026-11-25 07:00:00', TIMESTAMP'2026-11-25 19:00:00', 'outage',     'ALL',       'ALL',     'Mobile app outage: login and SPEI transfers failing', 'Release 8.4.0 of the BancoBricks app broke the login token refresh. For about 12 hours many app users could not log in or send SPEI transfers. Rolled back at 19:00.', false),
  ('E07', TIMESTAMP'2026-11-26 00:00:00', TIMESTAMP'2026-11-28 23:59:59', 'competitor', 'CDMX',      'ALL',     'NovaPay neobank promo: 15% yield + MXN 500 switching bonus', 'A competitor neobank (NovaPay, fictional) ran a 3-day social media campaign in CDMX targeting young digital customers: 15% annual yield and a MXN 500 bonus for moving the payroll.', false),
  ('E08', TIMESTAMP'2026-11-24 00:00:00', TIMESTAMP'2026-11-30 23:59:59', 'product',    'ALL',       'premium', 'Platinum card rewards cut (points 1.5x -> 1.0x)', 'The Platinum credit card reward rate was reduced and the annual fee kept. Premium customers were given a 7-day window to cancel without the annual fee.', false),
  ('E09', TIMESTAMP'2026-12-12 00:00:00', TIMESTAMP'2026-12-20 23:59:59', 'seasonal',   'ALL',       'payroll', 'Aguinaldo (year-end bonus) payments', 'Employers pay the legal year-end bonus by December 20. Payroll deposits and transfers out rise; expected seasonality, annotate only.', true)
-- @@
CREATE OR REPLACE TABLE {catalog}.bb_gold.injected_anomalies (
  anomaly_id        STRING,
  kpi               STRING,
  grain             STRING,
  period_start      TIMESTAMP,
  period_end        TIMESTAMP,
  region            STRING,
  dimension         STRING,
  dimension_value   STRING,
  direction         STRING,
  slice_change_pct  DOUBLE,
  root_cause        STRING,
  event_id          STRING,
  should_alert      BOOLEAN,
  expected_severity STRING,
  owner             STRING
) COMMENT 'Ground truth for evaluation: anomalies injected into the synthetic data and the correct diagnosis.'
-- @@
INSERT INTO {catalog}.bb_gold.injected_anomalies VALUES
  ('A1', 'account_closures',   'week', TIMESTAMP'2026-12-01 00:00:00', TIMESTAMP'2026-12-07 23:59:59', 'Monterrey', 'segment',  'payroll',      'spike',  70.0, 'New MXN 89 monthly fee on payroll accounts (Monterrey pilot)',  'E05', true,  'high',   '@pricing-team'),
  ('A2', 'complaints',         'day',  TIMESTAMP'2026-11-25 00:00:00', TIMESTAMP'2026-11-25 23:59:59', 'ALL',       'channel',  'app',          'spike', 200.0, 'Mobile app outage (release 8.4.0, login and SPEI failing)',    'E06', true,  'high',   '@digital-channels'),
  ('A3', 'account_closures',   'day',  TIMESTAMP'2026-11-26 00:00:00', TIMESTAMP'2026-11-28 23:59:59', 'CDMX',      'age_band', '18-29',        'spike',  90.0, 'NovaPay neobank promo targeting young digital customers',      'E07', true,  'medium', '@retention-team'),
  ('A4', 'card_cancellations', 'week', TIMESTAMP'2026-11-24 00:00:00', TIMESTAMP'2026-11-30 23:59:59', 'ALL',       'segment',  'premium',      'spike',  60.0, 'Platinum card rewards cut with a 7-day free cancellation window', 'E08', true,  'high',   '@cards-team'),
  ('A5', 'transfers_out_mxn',  'day',  TIMESTAMP'2026-11-13 00:00:00', TIMESTAMP'2026-11-16 23:59:59', 'ALL',       'segment',  'mass,payroll', 'spike',  35.0, 'November shopping long weekend (expected seasonality)',        'E04', false, 'none',   NULL)
-- @@
-- ---------------------------------------------------------------- customer panel (50k) for the churn model
CREATE OR REPLACE TABLE {catalog}.bb_silver.customers
COMMENT 'Customer master WITH PII (synthetic). 50,000 customers sampled for the churn model. Agents must never read this table.'
AS
WITH ids AS (SELECT id FROM range(1, 50001) AS t(id)),
u AS (
  SELECT id,
         pmod(xxhash64(id, 'region'), 1000000) / 1000000.0 AS u_region,
         pmod(xxhash64(id, 'segment'), 1000000) / 1000000.0 AS u_segment,
         pmod(xxhash64(id, 'age'), 1000000) / 1000000.0 AS u_age,
         pmod(xxhash64(id, 'channel'), 1000000) / 1000000.0 AS u_channel,
         pmod(xxhash64(id, 'tenure'), 1000000) / 1000000.0 AS u_tenure,
         pmod(xxhash64(id, 'first'), 20) AS i_first,
         pmod(xxhash64(id, 'last'), 20) AS i_last,
         pmod(xxhash64(id, 'last2'), 20) AS i_last2
  FROM ids
)
SELECT concat('C', lpad(CAST(id AS STRING), 7, '0')) AS customer_id,
       concat(element_at(array('Ana','Luis','Sofia','Carlos','Valeria','Jorge','Daniela','Miguel','Fernanda','Diego',
                               'Mariana','Ricardo','Paola','Alejandro','Lucia','Javier','Camila','Eduardo','Regina','Hector'), CAST(i_first AS INT) + 1), ' ',
              element_at(array('Garcia','Hernandez','Lopez','Martinez','Gonzalez','Perez','Rodriguez','Sanchez','Ramirez','Torres',
                               'Flores','Rivera','Gomez','Diaz','Cruz','Morales','Reyes','Ortiz','Castillo','Vargas'), CAST(i_last AS INT) + 1), ' ',
              element_at(array('Garcia','Hernandez','Lopez','Martinez','Gonzalez','Perez','Rodriguez','Sanchez','Ramirez','Torres',
                               'Flores','Rivera','Gomez','Diaz','Cruz','Morales','Reyes','Ortiz','Castillo','Vargas'), CAST(i_last2 AS INT) + 1)) AS full_name,
       concat('cliente', CAST(id AS STRING), '@example.com') AS email,
       concat('55', lpad(CAST(pmod(xxhash64(id, 'phone'), 100000000) AS STRING), 8, '0')) AS phone,
       CASE WHEN u_region < 0.34 THEN 'CDMX' WHEN u_region < 0.54 THEN 'Monterrey' WHEN u_region < 0.72 THEN 'Guadalajara'
            WHEN u_region < 0.88 THEN 'Puebla' ELSE 'Merida' END AS region,
       CASE WHEN u_segment < 0.50 THEN 'mass' WHEN u_segment < 0.80 THEN 'payroll' WHEN u_segment < 0.92 THEN 'premium' ELSE 'pyme' END AS segment,
       CAST(18 + floor(u_age * 57) AS INT) AS age,
       CASE WHEN u_age < 12 / 57.0 THEN '18-29' WHEN u_age < 27 / 57.0 THEN '30-44' WHEN u_age < 42 / 57.0 THEN '45-59' ELSE '60+' END AS age_band,
       CASE WHEN u_age < 27 / 57.0 THEN CASE WHEN u_channel < 0.70 THEN 'app' WHEN u_channel < 0.90 THEN 'web' ELSE 'branch' END
            ELSE CASE WHEN u_channel < 0.35 THEN 'app' WHEN u_channel < 0.60 THEN 'web' ELSE 'branch' END END AS primary_channel,
       CAST(1 + floor(u_tenure * u_tenure * 240) AS INT) AS tenure_months
FROM u
-- @@
CREATE OR REPLACE TABLE {catalog}.bb_ml.churn_features
COMMENT 'Churn model features per customer as of 2026-12-07 plus the label churned_90d (closed all accounts within 90 days, synthetic). customer_ref is a one-way hash of customer_id: the only identifier the agent ever sees.'
AS
WITH c AS (SELECT * FROM {catalog}.bb_silver.customers),
f AS (
  SELECT c.*,
         substr(sha2(concat('bb-salt-2026', customer_id), 256), 1, 12) AS customer_ref,
         CAST(1 + pmod(xxhash64(customer_id, 'prod'), 4) + CASE segment WHEN 'premium' THEN 2 WHEN 'payroll' THEN 1 ELSE 0 END AS INT) AS products_count,
         ROUND(CASE segment WHEN 'premium' THEN 180000 WHEN 'pyme' THEN 95000 WHEN 'payroll' THEN 24000 ELSE 8000 END
               * (0.3 + 1.4 * pmod(xxhash64(customer_id, 'bal'), 1000000) / 1000000.0), 2) AS avg_balance_mxn,
         ROUND(-40 + 60 * pmod(xxhash64(customer_id, 'btr'), 1000000) / 1000000.0
               - CASE WHEN region = 'CDMX' AND age_band = '18-29' THEN 12 ELSE 0 END, 1) AS balance_trend_3m_pct,
         CAST(floor(CASE primary_channel WHEN 'app' THEN 28 WHEN 'web' THEN 10 ELSE 2 END
               * (0.2 + 1.6 * pmod(xxhash64(customer_id, 'log'), 1000000) / 1000000.0)) AS INT) AS logins_30d,
         CAST(floor(pow(pmod(xxhash64(customer_id, 'cmp'), 1000000) / 1000000.0, 4) * 6)
              + CASE WHEN primary_channel = 'app' AND pmod(xxhash64(customer_id, 'out'), 10) < 3 THEN 1 ELSE 0 END AS INT) AS complaints_90d,
         CASE WHEN segment = 'payroll' THEN true WHEN segment = 'mass' AND pmod(xxhash64(customer_id, 'pay'), 10) < 2 THEN true ELSE false END AS has_payroll_deposit,
         ROUND(CASE WHEN region = 'Monterrey' AND segment = 'payroll' AND pmod(xxhash64(customer_id, 'fee'), 10) < 6 THEN 89.0
                    WHEN segment = 'mass' THEN 25.0 * pmod(xxhash64(customer_id, 'fee2'), 3) ELSE 0.0 END, 2) AS fee_charged_mxn_last_month,
         ROUND(-30 + 50 * pmod(xxhash64(customer_id, 'cst'), 1000000) / 1000000.0
               - CASE WHEN segment = 'premium' THEN 18 ELSE 0 END, 1) AS card_spend_trend_pct,
         CAST(floor(pow(pmod(xxhash64(customer_id, 'fin'), 1000000) / 1000000.0, 3) * 4)
              + CASE WHEN region = 'CDMX' AND age_band = '18-29' AND pmod(xxhash64(customer_id, 'nova'), 10) < 5 THEN 3 ELSE 0 END AS INT)
           AS transfers_to_fintech_30d
  FROM c
),
scored AS (
  SELECT *,
         -3.2
         - 0.006 * LEAST(tenure_months, 120)
         - 0.25 * products_count
         - 0.025 * balance_trend_3m_pct
         - 0.03 * LEAST(logins_30d, 40)
         + 0.45 * complaints_90d
         + 0.018 * fee_charged_mxn_last_month
         - 0.035 * card_spend_trend_pct * CASE WHEN segment = 'premium' THEN 1 ELSE 0.3 END
         + 0.55 * transfers_to_fintech_30d
         - CASE WHEN has_payroll_deposit THEN 0.3 ELSE 0 END AS logit
  FROM f
)
SELECT customer_id, customer_ref, region, segment, age_band, primary_channel, tenure_months, products_count,
       avg_balance_mxn, balance_trend_3m_pct, logins_30d, complaints_90d, has_payroll_deposit,
       fee_charged_mxn_last_month, card_spend_trend_pct, transfers_to_fintech_30d,
       (pmod(xxhash64(customer_id, 'label'), 1000000) / 1000000.0) < 1 / (1 + exp(-logit)) AS churned_90d
FROM scored
-- @@
CREATE OR REPLACE TABLE {catalog}.bb_gold.retention_offers (
  offer_id       STRING  COMMENT 'Offer identifier',
  segment        STRING  COMMENT 'Eligible segment (mass, payroll, premium, pyme) or ALL',
  driver         STRING  COMMENT 'Churn driver the offer addresses: fees | service_issues | competitor_rates | rewards | low_engagement',
  title          STRING  COMMENT 'Offer name',
  description    STRING  COMMENT 'What the customer gets',
  max_cost_mxn   DOUBLE  COMMENT 'Maximum cost per customer (MXN)',
  approval_level STRING  COMMENT 'Who must approve: retention_analyst | retention_manager | pricing_committee'
) COMMENT 'Retention playbook offers. The agent can only RECOMMEND them; a human approves every action.'
-- @@
INSERT INTO {catalog}.bb_gold.retention_offers VALUES
  ('O01', 'payroll', 'fees',             'Fee waiver 6 months',          'Waive the monthly payroll-account fee for 6 months if the payroll deposit stays.',           534.0,  'retention_analyst'),
  ('O02', 'mass',    'fees',             'Fee waiver 3 months',          'Waive account fees for 3 months.',                                                          150.0,  'retention_analyst'),
  ('O03', 'ALL',     'service_issues',   'Service recovery call + credit', 'Proactive call from the contact center with an apology and a MXN 150 credit.',            150.0,  'retention_analyst'),
  ('O04', 'ALL',     'competitor_rates', 'Bricks Ahorro+ 12% promo',      'Savings pocket at 12% annual yield for 6 months on up to MXN 50,000.',                     1800.0, 'retention_manager'),
  ('O05', 'premium', 'rewards',          'Platinum annual fee waiver',    'Waive next year''s Platinum annual fee and keep the 1.5x points for 6 months.',             2400.0, 'retention_manager'),
  ('O06', 'pyme',    'fees',             'PyME bundle discount',          '50% off the business-account bundle for 6 months.',                                         900.0,  'retention_analyst'),
  ('O07', 'ALL',     'low_engagement',   'Digital onboarding nudge',      'Guided app onboarding with cashback of MXN 100 on the first 3 digital payments.',           100.0,  'retention_analyst')
