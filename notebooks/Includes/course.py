"""Shared helpers for the BancoBricks Churn Watcher workshop notebooks (plain module, imported from each notebook).

    import sys, os; sys.path.insert(0, os.path.abspath("./Includes")); import course
    cfg = course.setup(spark, dbutils)       # adds ../src to sys.path, loads course_config
"""
from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

INCLUDES = Path(__file__).resolve().parent
NOTEBOOKS = INCLUDES.parent
REPO = NOTEBOOKS.parent
SRC = REPO / "src"

DEFAULT_CATALOG = "bancobricks_agents"
# Databricks PyPI proxy for LOCAL tooling (uv, agentbricks dev/deploy from a laptop where public PyPI is blocked).
# Serverless notebooks/jobs/serving in this workspace reach public PyPI directly and CANNOT reach this proxy.
PIP_INDEX = "https://pypi-proxy.cloud.databricks.com/simple/"
PINNED = (
    "mlflow==3.18.0 langgraph==1.2.22 databricks-langchain==0.21.0 databricks-agents==1.13.0 "
    "databricks-sdk==0.170.0"
)


# ----------------------------------------------------------------------------- config
def config_table(catalog: str) -> str:
    return f"{catalog}.agent_tools.course_config"


def save_config(spark, catalog: str, values: dict) -> None:
    spark.sql(f"CREATE TABLE IF NOT EXISTS {config_table(catalog)} (key STRING, value STRING, updated_at TIMESTAMP) "
              "COMMENT 'Resource ids created by 00_Setup_Instructor and read by every course notebook'")
    for k, v in values.items():
        spark.sql(f"""MERGE INTO {config_table(catalog)} t USING (SELECT '{k}' AS key, {_sql_str(v)} AS value) s
                      ON t.key = s.key
                      WHEN MATCHED THEN UPDATE SET value = s.value, updated_at = current_timestamp()
                      WHEN NOT MATCHED THEN INSERT (key, value, updated_at) VALUES (s.key, s.value, current_timestamp())""")


def load_config(spark, catalog: str) -> dict:
    try:
        rows = spark.sql(f"SELECT key, value FROM {config_table(catalog)}").collect()
    except Exception:
        return {"catalog": catalog}
    cfg = {r.key: r.value for r in rows}
    cfg["catalog"] = catalog
    return cfg


def _sql_str(v) -> str:
    return "NULL" if v is None else "'" + str(v).replace("'", "''") + "'"


def setup(spark, dbutils, *, catalog: str | None = None, export_env: bool = True) -> dict:
    """Common notebook setup: catalog widget, src on sys.path, config + env vars for churn_watcher_core."""
    try:
        dbutils.widgets.text("catalog", DEFAULT_CATALOG, "Catalog")
        catalog = catalog or dbutils.widgets.get("catalog")
    except Exception:
        catalog = catalog or DEFAULT_CATALOG
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    cfg = load_config(spark, catalog)
    if export_env:
        env_map = {"catalog": "CHURN_WATCHER_CATALOG", "warehouse_id": "CHURN_WATCHER_WAREHOUSE_ID",
                   "genie_space_id": "CHURN_WATCHER_GENIE_SPACE_ID", "vs_index": "CHURN_WATCHER_VS_INDEX",
                   "llm_endpoint": "CHURN_WATCHER_LLM"}
        for k, env in env_map.items():
            if cfg.get(k):
                os.environ[env] = cfg[k]
    spark.sql(f"USE CATALOG {catalog}")
    return cfg


# ----------------------------------------------------------------------------- SQL files
def split_statements(text: str) -> list[str]:
    parts, cur = [], []
    for line in text.splitlines():
        if line.strip() == "-- @@":
            parts.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    parts.append("\n".join(cur))
    out = []
    for p in parts:
        code = "\n".join(l for l in p.splitlines() if not l.strip().startswith("--")).strip()
        if code:
            out.append(p.strip())
    return out


def run_sql_file(spark, name: str, catalog: str, verbose: bool = True) -> None:
    text = (INCLUDES / "sql" / name).read_text()
    stmts = split_statements(text)
    for i, s in enumerate(stmts, 1):
        s = s.replace("{catalog}", catalog)
        first = next(l for l in s.splitlines() if l.strip() and not l.strip().startswith("--"))
        spark.sql(s)
        if verbose:
            print(f"  [{name} {i}/{len(stmts)}] {first[:100]}")


# ----------------------------------------------------------------------------- display helpers
_COLORS = {"note": ("#1976d2", "#e3f2fd", "NOTA"), "tip": ("#4caf50", "#e8f5e9", "TIP"),
           "warn": ("#ff9800", "#fff3e0", "ATENCIÓN"), "req": ("#f44336", "#ffebee", "REQUERIDO")}


def callout(kind: str, text_html: str) -> str:
    border, bg, label = _COLORS[kind]
    return (f'<div style="border-left:4px solid {border};background:{bg};padding:12px 16px;border-radius:4px;'
            f'margin:10px 0;font-family:system-ui,sans-serif;font-size:14px;"><b style="color:{border};">{label}:</b> '
            f"{text_html}</div>")


def print_run(messages, max_len: int = 240) -> None:
    """Pretty-print a LangGraph message list: tool calls, tool results and the final answer."""
    for m in messages:
        calls = getattr(m, "tool_calls", None) or []
        if m.type == "human":
            print(f"USER  > {m.content}")
        elif calls:
            for c in calls:
                print(f"CALL  > {c['name'].split('__')[-1]}({json.dumps(c['args'])[:max_len]})")
        elif m.type == "tool":
            print(f"  TOOL< {str(m.content)[:max_len].replace(chr(10), ' ')}")
        elif m.type == "ai":
            content = m.content if isinstance(m.content, str) else " ".join(
                b.get("text", "") for b in m.content if isinstance(b, dict))
            print(f"\nAGENT > {content}")


def final_text(messages) -> str:
    m = messages[-1]
    return m.content if isinstance(m.content, str) else " ".join(
        b.get("text", "") for b in m.content if isinstance(b, dict))


def slack_preview(title: str, body: str) -> str:
    """Render a Slack-like card in notebook output (for shadow mode demos)."""
    body_html = html.escape(body).replace("\n", "<br>")
    return (
        '<div style="font-family:Lato,system-ui,sans-serif;border:1px solid #ddd;border-radius:8px;padding:12px 16px;'
        'max-width:720px;background:#fff;"><div style="display:flex;gap:10px;align-items:center;">'
        '<div style="width:36px;height:36px;border-radius:6px;background:#B23A20;color:#fff;display:flex;'
        'align-items:center;justify-content:center;font-weight:700;">CW</div><div><b>Churn Watcher · BancoBricks</b> '
        '<span style="background:#eee;border-radius:3px;font-size:11px;padding:1px 4px;">APP</span><br>'
        f'<span style="font-size:15px;font-weight:700;">{html.escape(title)}</span></div></div>'
        f'<div style="margin-top:8px;font-size:14px;line-height:1.45;">{body_html}</div></div>'
    )


# ----------------------------------------------------------------------------- workshop access (co-instructors)
def _patch_permissions(w, object_type: str, object_id: str, principals: list[str], level: str) -> str:
    acl = [{"user_name" if "@" in p else "group_name": p, "permission_level": level} for p in principals]
    w.api_client.do("PATCH", f"/api/2.0/permissions/{object_type}/{object_id}", body={"access_control_list": acl})
    return level


def grant_workshop_access(w, principals: list[str], cfg: dict, *, bundle_root: str | None = None) -> list[str]:
    """Give co-instructors (users or groups) full control of every workspace object of the workshop.
    Idempotent and best-effort: objects that do not exist yet are reported and skipped."""
    out = []

    def attempt(label, fn):
        try:
            out.append(f"✅ {label}: {fn()}")
        except Exception as e:  # not created yet / not supported in this workspace
            out.append(f"⏭️  {label}: {str(e)[:120]}")

    if not principals:
        return ["no co-instructors configured"]
    if cfg.get("warehouse_id"):
        attempt("warehouse", lambda: _patch_permissions(w, "warehouses", cfg["warehouse_id"], principals, "CAN_MANAGE"))
    if cfg.get("genie_space_id"):
        attempt("genie space", lambda: _patch_permissions(w, "genie", cfg["genie_space_id"], principals, "CAN_MANAGE"))
    if cfg.get("vs_endpoint"):
        attempt("vector search endpoint", lambda: _patch_permissions(
            w, "vector-search-endpoints", w.vector_search_endpoints.get_endpoint(cfg["vs_endpoint"]).id, principals, "CAN_MANAGE"))
    if cfg.get("experiment"):
        attempt("mlflow experiment", lambda: _patch_permissions(
            w, "experiments", w.experiments.get_by_name(cfg["experiment"]).experiment.experiment_id, principals, "CAN_MANAGE"))
    if cfg.get("serving_endpoint"):
        attempt("serving endpoint", lambda: _patch_permissions(
            w, "serving-endpoints", w.serving_endpoints.get(cfg["serving_endpoint"]).id, principals, "CAN_MANAGE"))
    if cfg.get("app_name"):
        attempt("databricks app", lambda: _patch_permissions(w, "apps", cfg["app_name"], principals, "CAN_MANAGE"))
    if cfg.get("secret_scope"):
        def scope_acl():
            from databricks.sdk.service.workspace import AclPermission
            for p in principals:
                w.secrets.put_acl(cfg["secret_scope"], p, AclPermission.MANAGE)
            return "MANAGE"
        attempt("secret scope", scope_acl)
    if bundle_root:
        root = bundle_root if bundle_root.startswith("/Workspace") else None
        if root:
            attempt("workshop folder", lambda: _patch_permissions(
                w, "directories", str(w.workspace.get_status(root.removeprefix("/Workspace")).object_id), principals, "CAN_MANAGE"))
    return out
