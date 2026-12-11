-- BancoBricks · Churn Watcher · governed tools (Unity Catalog SQL table functions).
-- The COMMENTs are the "tool description" the LLM reads: they must say WHEN to use the tool,
-- what each parameter accepts (with examples) and what comes back.
-- Placeholders: {catalog}. Statements separated by "-- @@".

CREATE OR REPLACE FUNCTION {catalog}.agent_tools.detect_churn_anomalies(
  kpi          STRING COMMENT 'KPI to scan. One of: account_closures (accounts closed by customers), card_cancellations (credit cards cancelled), complaints (complaints and claims received), transfers_out_mxn (MXN transferred out to other banks), new_accounts (accounts opened).',
  grain        STRING COMMENT 'Time grain. One of: day, week (7-day buckets ending on end_date, i.e. week over week).',
  start_date   DATE   COMMENT 'First date to scan as YYYY-MM-DD, e.g. 2026-12-01 (plain value, no SQL literal).',
  end_date     DATE   COMMENT 'Last date to scan (inclusive) as YYYY-MM-DD, e.g. 2026-12-07. Data is available up to 2026-12-07.',
  z_threshold  DOUBLE DEFAULT 3.0 COMMENT 'Minimum absolute z-score to report. Default 3.0. Lower it (e.g. 2.0) only to explore.'
)
RETURNS TABLE (
  episode_start TIMESTAMP, episode_end TIMESTAMP, n_periods INT, scope STRING, scope_value STRING, kpi STRING, grain STRING,
  direction STRING, avg_pct_change DOUBLE, peak_pct_change DOUBLE, peak_z_score DOUBLE, actual DOUBLE, baseline DOUBLE
)
COMMENT 'Use FIRST to find unexpected spikes or drops in a BancoBricks retention KPI. Compares each period against the same slot of the previous 4 weeks (same weekday for day, previous 4 weeks for week) at two scopes: total (whole bank, scope_value ALL) and per region (CDMX, Monterrey, Guadalajara, Puebla, Merida). Consecutive anomalous periods with the same scope and direction are merged into one EPISODE (episode_start..episode_end, n_periods). Returns episodes whose peak |z| >= z_threshold, strongest first; pct values are in percent, actual/baseline are summed over the episode. Use episode_start as period_start (and the same grain) when calling decompose_churn_change. A detected anomaly is not yet a diagnosis: next call decompose_churn_change to find which segment drives it and get_business_context to check known events (some, like seasonal shopping weekends, are expected).'
RETURN
WITH s AS (
  SELECT CASE grain WHEN 'day' THEN CAST(event_date AS TIMESTAMP)
                    ELSE CAST(date_sub(end_date, 7 * CAST(floor(datediff(end_date, event_date) / 7) AS INT) + 6) AS TIMESTAMP) END AS period_start,
         region,
         CASE kpi WHEN 'account_closures'   THEN CAST(account_closures AS DOUBLE)
                  WHEN 'card_cancellations' THEN CAST(card_cancellations AS DOUBLE)
                  WHEN 'complaints'         THEN CAST(complaints AS DOUBLE)
                  WHEN 'transfers_out_mxn'  THEN transfers_out_mxn
                  WHEN 'new_accounts'       THEN CAST(new_accounts AS DOUBLE) END AS v
  FROM {catalog}.bb_gold.fact_churn_daily
  WHERE event_date <= end_date AND grain IN ('day', 'week')
),
agg AS (
  SELECT period_start, 'total' AS scope, 'ALL' AS scope_value, SUM(v) AS actual FROM s GROUP BY period_start
  UNION ALL
  SELECT period_start, 'region' AS scope, region AS scope_value, SUM(v) AS actual FROM s GROUP BY period_start, region
),
slotted AS (
  SELECT *, CASE grain WHEN 'day' THEN dayofweek(period_start) ELSE 0 END AS slot FROM agg
),
stats AS (
  SELECT *,
         AVG(actual)         OVER (PARTITION BY scope, scope_value, slot ORDER BY period_start ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS baseline,
         STDDEV_SAMP(actual) OVER (PARTITION BY scope, scope_value, slot ORDER BY period_start ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS sd,
         COUNT(actual)       OVER (PARTITION BY scope, scope_value, slot ORDER BY period_start ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS n
  FROM slotted
),
scored AS (
  SELECT period_start, scope, scope_value, actual, baseline,
         100 * (actual - baseline) / baseline AS pct_change,
         (actual - baseline) / GREATEST(sd, 0.03 * baseline) AS z_score,
         CASE WHEN actual >= baseline THEN 'spike' ELSE 'drop' END AS direction,
         CAST(unix_seconds(period_start) / CASE grain WHEN 'day' THEN 86400 ELSE 604800 END AS BIGINT) AS period_idx
  FROM stats
  WHERE n = 4 AND baseline > 0
    AND CAST(period_start AS DATE) BETWEEN start_date AND end_date
),
flagged AS (
  SELECT *, period_idx - ROW_NUMBER() OVER (PARTITION BY scope, scope_value, direction ORDER BY period_start) AS island
  FROM scored
  WHERE abs(z_score) >= z_threshold
),
episodes AS (
  SELECT MIN(period_start) AS episode_start,
         MAX(period_start) + CASE grain WHEN 'day' THEN INTERVAL 1439 MINUTES ELSE INTERVAL 10079 MINUTES END AS episode_end,
         CAST(COUNT(*) AS INT) AS n_periods, scope, scope_value, kpi AS kpi, grain AS grain, direction,
         ROUND(100 * (SUM(actual) - SUM(baseline)) / SUM(baseline), 1) AS avg_pct_change,
         ROUND(MAX_BY(pct_change, abs(z_score)), 1) AS peak_pct_change,
         ROUND(MAX_BY(z_score, abs(z_score)), 2) AS peak_z_score,
         ROUND(SUM(actual), 2) AS actual, ROUND(SUM(baseline), 2) AS baseline
  FROM flagged
  GROUP BY scope, scope_value, direction, island
)
SELECT * FROM episodes
ORDER BY abs(peak_z_score) DESC
LIMIT 20
-- @@
CREATE OR REPLACE FUNCTION {catalog}.agent_tools.decompose_churn_change(
  kpi          STRING    COMMENT 'KPI to decompose: account_closures, card_cancellations, complaints, transfers_out_mxn or new_accounts.',
  grain        STRING    COMMENT 'Same grain used in detect_churn_anomalies: day or week.',
  period_start TIMESTAMP COMMENT 'episode_start returned by detect_churn_anomalies as YYYY-MM-DD HH:MM:SS, e.g. 2026-11-25 00:00:00 (plain value). For week use the 7-day bucket start, e.g. 2026-12-01 00:00:00.',
  dimension    STRING    COMMENT 'Dimension to break the change down by: region (CDMX, Monterrey, Guadalajara, Puebla, Merida), segment (mass, payroll, premium, pyme), channel (app, web, branch = primary channel of the customer) or age_band (18-29, 30-44, 45-59, 60+).',
  region_filter STRING DEFAULT NULL COMMENT 'Optional region to restrict the analysis (CDMX, Monterrey, Guadalajara, Puebla, Merida). Use it when the anomaly was detected at region scope. NULL = whole bank.'
)
RETURNS TABLE (
  dimension_value STRING, actual DOUBLE, baseline DOUBLE, delta DOUBLE, pct_change DOUBLE, contribution_pct DOUBLE
)
COMMENT 'Use AFTER detect_churn_anomalies to explain WHERE a change comes from. Breaks the KPI change of one period down by a dimension and returns, per value, the actual vs baseline (average of the same slot in the previous 4 weeks), the change in percent and contribution_pct = share of the total change explained by that value (sums to ~100). The value with the largest absolute contribution_pct AND a large pct_change is the likely driver. Call it for several dimensions (segment, channel, age_band) to isolate the cause.'
RETURN
WITH s AS (
  SELECT event_date, region, segment, channel, age_band,
         CASE kpi WHEN 'account_closures'   THEN CAST(account_closures AS DOUBLE)
                  WHEN 'card_cancellations' THEN CAST(card_cancellations AS DOUBLE)
                  WHEN 'complaints'         THEN CAST(complaints AS DOUBLE)
                  WHEN 'transfers_out_mxn'  THEN transfers_out_mxn
                  WHEN 'new_accounts'       THEN CAST(new_accounts AS DOUBLE) END AS v
  FROM {catalog}.bb_gold.fact_churn_daily
  WHERE region_filter IS NULL OR region = region_filter
),
tagged AS (
  SELECT CASE dimension WHEN 'region' THEN region WHEN 'segment' THEN segment
                        WHEN 'channel' THEN channel WHEN 'age_band' THEN age_band END AS dimension_value,
         CASE
           WHEN grain = 'day'
                AND pmod(datediff(CAST(period_start AS DATE), event_date), 7) = 0
                AND datediff(CAST(period_start AS DATE), event_date) BETWEEN 0 AND 28
             THEN CAST(datediff(CAST(period_start AS DATE), event_date) / 7 AS INT)
           WHEN grain = 'week'
                AND datediff(date_add(CAST(period_start AS DATE), 6), event_date) BETWEEN 0 AND 34
             THEN CAST(floor(datediff(date_add(CAST(period_start AS DATE), 6), event_date) / 7) AS INT)
         END AS k,
         v
  FROM s
),
per_value AS (
  SELECT dimension_value,
         SUM(CASE WHEN k = 0 THEN v ELSE 0 END)                 AS actual,
         SUM(CASE WHEN k BETWEEN 1 AND 4 THEN v ELSE 0 END) / 4 AS baseline
  FROM tagged
  WHERE k IS NOT NULL AND dimension_value IS NOT NULL
  GROUP BY dimension_value
)
SELECT dimension_value,
       ROUND(actual, 2) AS actual,
       ROUND(baseline, 2) AS baseline,
       ROUND(actual - baseline, 2) AS delta,
       ROUND(100 * (actual - baseline) / NULLIF(baseline, 0), 1) AS pct_change,
       ROUND(100 * (actual - baseline) / NULLIF(SUM(actual - baseline) OVER (), 0), 1) AS contribution_pct
FROM per_value
ORDER BY abs(actual - baseline) DESC
-- @@
CREATE OR REPLACE FUNCTION {catalog}.agent_tools.get_business_context(
  start_ts TIMESTAMP COMMENT 'Start of the window as YYYY-MM-DD HH:MM:SS, e.g. 2026-11-25 00:00:00 (plain value). Use a window that covers the anomaly (for churn KPIs include a few days BEFORE the episode: customers react with delay).',
  end_ts   TIMESTAMP COMMENT 'End of the window as YYYY-MM-DD HH:MM:SS, e.g. 2026-11-25 23:59:59 (plain value).'
)
RETURNS TABLE (
  event_id STRING, start_ts TIMESTAMP, end_ts TIMESTAMP, event_type STRING,
  region STRING, segment STRING, title STRING, description STRING, is_expected BOOLEAN
)
COMMENT 'Use to explain WHY a KPI moved. Returns the BancoBricks business events overlapping the window: pricing and fee changes, product changes, app outages, competitor moves, holidays and seasonality (shopping weekends, year-end bonus). Each event has the affected region and segment. is_expected = TRUE means the business considers the movement normal: annotate it but do NOT raise an alert.'
RETURN
SELECT event_id, start_ts, end_ts, event_type, region, segment, title, description, is_expected
FROM {catalog}.bb_gold.business_events
WHERE start_ts <= get_business_context.end_ts AND end_ts >= get_business_context.start_ts
ORDER BY start_ts
-- @@
CREATE OR REPLACE FUNCTION {catalog}.agent_tools.get_at_risk_customers(
  region  STRING COMMENT 'Region to filter: CDMX, Monterrey, Guadalajara, Puebla, Merida, or ALL for the whole bank.',
  segment STRING COMMENT 'Customer segment to filter: mass, payroll, premium, pyme, or ALL.',
  top_n   INT DEFAULT 10 COMMENT 'How many customers to return (max 25). Default 10.'
)
RETURNS TABLE (
  customer_ref STRING, region STRING, segment STRING, age_band STRING, primary_channel STRING, tenure_months INT,
  churn_score DOUBLE, risk_tier STRING, main_driver STRING, recommended_offer_id STRING, recommended_offer STRING,
  offer_max_cost_mxn DOUBLE, approval_level STRING, segment_customers_scored BIGINT, segment_high_risk_pct DOUBLE
)
COMMENT 'Use AFTER diagnosing a churn anomaly to size the problem and plan the retention response. Returns the customers with the highest churn probability (churn_score 0-1 from the BancoBricks ML churn model, batch-scored daily) in a region and segment, with their main churn driver (fees, service_issues, competitor_rates, rewards, low_engagement) and the retention offer the playbook recommends. Also returns how many customers of that slice were scored and the percent at high risk. Customers are identified ONLY by customer_ref (an anonymous hash): never ask for names, emails or phone numbers. Offers are recommendations; a human approves every action.'
RETURN
WITH slice AS (
  SELECT * FROM {catalog}.bb_gold.customer_churn_scores
  WHERE (get_at_risk_customers.region = 'ALL' OR region = get_at_risk_customers.region)
    AND (get_at_risk_customers.segment = 'ALL' OR segment = get_at_risk_customers.segment)
),
sizing AS (
  SELECT COUNT(*) AS n, ROUND(100.0 * AVG(CASE WHEN risk_tier = 'high' THEN 1 ELSE 0 END), 1) AS high_pct FROM slice
),
offer AS (
  SELECT s.*, o.offer_id, o.title, o.max_cost_mxn, o.approval_level,
         ROW_NUMBER() OVER (PARTITION BY s.customer_ref ORDER BY CASE WHEN o.segment = s.segment THEN 0 ELSE 1 END, o.max_cost_mxn) AS rn
  FROM slice s
  LEFT JOIN {catalog}.bb_gold.retention_offers o
    ON o.driver = s.main_driver AND (o.segment = s.segment OR o.segment = 'ALL')
)
SELECT customer_ref, region, segment, age_band, primary_channel, tenure_months,
       ROUND(churn_score, 3) AS churn_score, risk_tier, main_driver,
       offer_id AS recommended_offer_id, title AS recommended_offer, max_cost_mxn AS offer_max_cost_mxn, approval_level,
       (SELECT n FROM sizing) AS segment_customers_scored, (SELECT high_pct FROM sizing) AS segment_high_risk_pct
FROM (SELECT *, ROW_NUMBER() OVER (ORDER BY churn_score DESC, customer_ref) AS rk FROM offer WHERE rn = 1)
WHERE rk <= LEAST(COALESCE(top_n, 10), 25)
ORDER BY churn_score DESC
