-- BancoBricks · Churn Watcher · least-privilege grants for the AGENT identities (endpoint SP, Agent Bricks App SP).
-- Re-run after every setup: CREATE OR REPLACE FUNCTION / TABLE drops existing grants on that object.
-- Placeholders: {catalog}, {principal}. Note what is NOT granted: bb_silver (PII) and bb_ml (raw features).
GRANT USE CATALOG ON CATALOG {catalog} TO `{principal}`
-- @@
GRANT USE SCHEMA, SELECT ON SCHEMA {catalog}.bb_gold TO `{principal}`
-- @@
GRANT USE SCHEMA ON SCHEMA {catalog}.agent_tools TO `{principal}`
-- @@
GRANT EXECUTE ON FUNCTION {catalog}.agent_tools.detect_churn_anomalies TO `{principal}`
-- @@
GRANT EXECUTE ON FUNCTION {catalog}.agent_tools.decompose_churn_change TO `{principal}`
-- @@
GRANT EXECUTE ON FUNCTION {catalog}.agent_tools.get_business_context TO `{principal}`
-- @@
GRANT EXECUTE ON FUNCTION {catalog}.agent_tools.get_at_risk_customers TO `{principal}`
-- @@
GRANT SELECT, MODIFY ON TABLE {catalog}.agent_tools.alert_drafts TO `{principal}`
-- @@
GRANT SELECT ON TABLE {catalog}.agent_tools.course_config TO `{principal}`
