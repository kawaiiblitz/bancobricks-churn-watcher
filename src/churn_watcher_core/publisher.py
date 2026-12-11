"""Slack publisher: posts APPROVED drafts through a Unity Catalog HTTP connection.

The agent never sees Slack credentials. The webhook URL lives in a secret scope and is read by SQL's
secret() inside http_request(), executed by the publisher job's identity (which alone has USE CONNECTION).

Setup (once, by an admin):
  databricks secrets create-scope bancobricks_agents
  databricks secrets put-secret bancobricks_agents slack_webhook_url   # full https://hooks.slack.com/services/... URL
  -> notebooks 04/07 create the connection (ensure_connection):
  CREATE CONNECTION slack_bancobricks TYPE HTTP
    OPTIONS (host 'https://hooks.slack.com', port '443', base_path '/services/', bearer_token 'unused-for-webhooks')
"""
from __future__ import annotations

import json

SECRET_SCOPE = "bancobricks_agents"
SECRET_KEY = "slack_webhook_url"                  # business channel (#retencion-alertas), full webhook URL
REVIEW_SECRET_KEY = "slack_review_webhook_url"    # optional separate analysts channel; defaults to SECRET_KEY


def _path_expr(key: str) -> str:
    """SQL expression: the webhook path after https://hooks.slack.com/services/ (accepts a full URL or just the path)."""
    return f"regexp_replace(secret('{SECRET_SCOPE}', '{key}'), '^https://hooks.slack.com/services/', '')"


def secret_available(dbutils, key: str = SECRET_KEY) -> bool:
    try:
        return key in [k.key for k in dbutils.secrets.list(SECRET_SCOPE)]
    except Exception:
        return False


def connection_exists(spark, connection: str) -> bool:
    try:
        return any(r[0] == connection for r in spark.sql("SHOW CONNECTIONS").collect())
    except Exception:
        return False


def ensure_connection(spark, connection: str) -> None:
    spark.sql(f"""CREATE CONNECTION IF NOT EXISTS {connection} TYPE HTTP
                  OPTIONS (host 'https://hooks.slack.com', port '443', base_path '/services/', bearer_token 'unused-for-webhooks')
                  COMMENT 'Slack incoming webhook for the BancoBricks Churn Watcher business channel (webhook URL in secret scope {SECRET_SCOPE})'""")


def retention_line(retention_actions: str | None) -> str | None:
    try:
        a = json.loads(retention_actions or "{}")
    except Exception:
        return None
    if not a.get("offer_id"):
        return None
    parts = [f"*Acción de retención recomendada:* {a.get('offer_id')} {a.get('offer', '')}".strip()]
    if a.get("customers_high_risk_pct") is not None:
        parts.append(f"{a['customers_high_risk_pct']}% del segmento en riesgo alto")
    if a.get("approval_level"):
        parts.append(f"aprueba: {a['approval_level']}")
    return " · ".join(parts)


def slack_payload(title: str, body: str, severity: str, retention_actions: str | None = None) -> dict:
    blocks = [
        {"type": "header", "text": {"type": "plain_text", "text": title[:150], "emoji": True}},
        {"type": "section", "text": {"type": "mrkdwn", "text": body[:2900]}},
    ]
    line = retention_line(retention_actions)
    if line:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": line[:2900]}})
    return {"text": title, "blocks": blocks + [
        {"type": "context", "elements": [{"type": "mrkdwn", "text": f"Churn Watcher · BancoBricks · severidad *{severity}* · borrador aprobado"}]},
    ]}


def publish_approved(spark, drafts_table: str, connection: str, *, dry_run: bool = False, limit: int = 10) -> list[dict]:
    """Post APPROVED drafts. dry_run=True (or no webhook configured) returns the payloads without posting."""
    rows = spark.sql(f"""SELECT alert_key, title, body, severity, retention_actions FROM {drafts_table}
                         WHERE status = 'APPROVED' AND posted_at IS NULL ORDER BY created_at LIMIT {int(limit)}""").collect()
    results = []
    for r in rows:
        payload = slack_payload(r.title, r.body, r.severity, r.retention_actions)
        if dry_run:
            results.append({"alert_key": r.alert_key, "status": "DRY_RUN", "payload": payload})
            continue
        resp = spark.sql(
            f"""SELECT http_request(conn => '{connection}', method => 'POST',
                                    path => {_path_expr(SECRET_KEY)},
                                    headers => map('Content-Type', 'application/json'),
                                    json => :payload) AS r""",
            args={"payload": json.dumps(payload)}).first().r
        ok = resp.status_code == 200
        if ok:
            spark.sql(f"UPDATE {drafts_table} SET status = 'POSTED', posted_at = current_timestamp() WHERE alert_key = :k",
                      args={"k": r.alert_key})
        results.append({"alert_key": r.alert_key, "status": "POSTED" if ok else f"HTTP_{resp.status_code}",
                        "response": str(resp.text)[:200]})
    return results


def review_payload(title: str, body: str, severity: str, alert_key: str) -> dict:
    """Message for the analysts' channel: the proposed story, quoted, plus how to approve it."""
    quoted = "\n".join("> " + line for line in body[:2600].splitlines())
    return {"text": f"Revisión requerida: {title}", "blocks": [
        {"type": "header", "text": {"type": "plain_text", "text": f"Revisión requerida: {title}"[:150], "emoji": True}},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*Historia propuesta*\n{quoted}"}},
        {"type": "context", "elements": [{"type": "mrkdwn", "text": f"Churn Watcher · severidad *{severity}* · `{alert_key}`"}]},
        {"type": "actions", "elements": [
            {"type": "button", "action_id": "approve", "style": "primary", "value": alert_key,
             "text": {"type": "plain_text", "text": "Aprobar y publicar"}},
            {"type": "button", "action_id": "reject", "style": "danger", "value": alert_key,
             "text": {"type": "plain_text", "text": "Rechazar"}}]},
    ]}


def notify_reviewers(spark, drafts_table: str, connection: str, *, run_id: str | None = None,
                     secret_key: str = SECRET_KEY, dry_run: bool = False, limit: int = 10) -> list[dict]:
    """Send PROPOSED drafts to the analysts' channel (by default the same webhook as the publisher).
    Does not change their status: a human still approves."""
    where = "status = 'PROPOSED'" + (" AND run_id = :run_id" if run_id else "")
    rows = spark.sql(f"""SELECT alert_key, title, body, severity FROM {drafts_table}
                         WHERE {where} ORDER BY created_at LIMIT {int(limit)}""",
                     args={"run_id": run_id} if run_id else None).collect()
    results = []
    for r in rows:
        payload = review_payload(r.title, r.body, r.severity, r.alert_key)
        if dry_run:
            results.append({"alert_key": r.alert_key, "status": "DRY_RUN", "payload": payload})
            continue
        resp = spark.sql(
            f"""SELECT http_request(conn => '{connection}', method => 'POST',
                                    path => {_path_expr(secret_key)},
                                    headers => map('Content-Type', 'application/json'),
                                    json => :payload) AS r""",
            args={"payload": json.dumps(payload)}).first().r
        results.append({"alert_key": r.alert_key, "status": "SENT_FOR_REVIEW" if resp.status_code == 200 else f"HTTP_{resp.status_code}"})
    return results
