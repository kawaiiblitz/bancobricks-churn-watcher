"""Tools for the Churn Watcher agent (BancoBricks).

Four kinds of tools, all governed by Unity Catalog:
  * UC functions (detect / decompose / business context / at-risk customers) -> read-only, run on a SQL warehouse
  * Vector Search retriever over the knowledge docs (runbook, playbook, policy)  -> read-only
  * Genie space over the metric views (free-form drill-down)                     -> read-only
  * propose_retention_alert                                                      -> the ONLY write: a draft for human approval
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem, StatementState
from langchain_core.tools import BaseTool, tool

from .config import Settings

SEVERITIES = ("high", "medium", "low")
KPIS = ("account_closures", "card_cancellations", "complaints", "transfers_out_mxn", "new_accounts")


# --------------------------------------------------------------------------- SQL helper
def run_sql(w: WorkspaceClient, warehouse_id: str, statement: str, params: dict | None = None) -> list[list]:
    parameters = [StatementParameterListItem(name=k, value=None if v is None else str(v)) for k, v in (params or {}).items()]
    r = w.statement_execution.execute_statement(
        warehouse_id=warehouse_id, statement=statement, parameters=parameters, wait_timeout="50s"
    )
    while r.status.state in (StatementState.PENDING, StatementState.RUNNING):
        r = w.statement_execution.get_statement(r.statement_id)
    if r.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(r.status.error.message if r.status.error else str(r.status.state))
    return (r.result.data_array or []) if r.result else []


def resolve_warehouse(w: WorkspaceClient, settings: Settings) -> str:
    if settings.warehouse_id:
        return settings.warehouse_id
    for wh in w.warehouses.list():
        if wh.enable_serverless_compute:
            return wh.id
    raise RuntimeError("No serverless SQL warehouse found; set CHURN_WATCHER_WAREHOUSE_ID")


# --------------------------------------------------------------------------- UC functions
def uc_function_tools(settings: Settings, w: WorkspaceClient | None = None) -> list[BaseTool]:
    """Expose the UC functions as LangChain tools. The tool description = the function COMMENT."""
    from databricks_langchain import DatabricksFunctionClient, UCFunctionToolkit, set_uc_function_client

    client = DatabricksFunctionClient(client=w) if w is not None else DatabricksFunctionClient()
    set_uc_function_client(client)
    return UCFunctionToolkit(function_names=settings.uc_function_names, client=client).tools


# --------------------------------------------------------------------------- Vector Search
def knowledge_tool(settings: Settings, w: WorkspaceClient) -> BaseTool:
    """Retriever over the knowledge docs, built on the SDK so it works with any WorkspaceClient auth
    (CLI OAuth locally, automatic auth passthrough on Model Serving, the App's service principal).
    databricks_langchain.VectorSearchRetrieverTool is the drop-in alternative shown in notebook 03."""
    index_name = settings.knowledge_index

    @tool
    def search_bank_knowledge(query: str) -> str:
        """Search BancoBricks' knowledge base (in Spanish): KPI definitions, the alerting runbook and severity matrix,
        KPI owners (which team to tag), the retention playbook (which offer for which churn driver), the data/privacy
        policy and the Slack story format. Use it before classifying severity, recommending a retention offer or
        writing a Slack story. Input: a short natural-language query, preferably in Spanish."""
        try:
            r = w.vector_search_indexes.query_index(
                index_name=index_name, columns=["doc_id", "title", "content"], query_text=query, num_results=3
            )
        except Exception as e:  # index not ready / no permission: degrade gracefully
            return f"KNOWLEDGE_UNAVAILABLE: {e}"
        rows = (r.result.data_array or []) if r.result else []
        return json.dumps([{"doc_id": d[0], "title": d[1], "content": d[2]} for d in rows], ensure_ascii=False)

    return search_bank_knowledge


# --------------------------------------------------------------------------- Genie (SDK fallback when managed MCP is off)
def genie_tool(settings: Settings, w: WorkspaceClient) -> BaseTool:
    space_id = settings.genie_space_id

    @tool
    def ask_genie(question: str) -> str:
        """Ask BancoBricks' retention KPI Genie space a free-form analytical question in natural language, e.g.
        'cierres de cuenta por segmento y rango de edad en Monterrey del 2026-12-01 al 2026-12-07'.
        Genie writes SQL over the governed metric views (mv_retention_kpis, mv_churn_risk) and the business
        calendar. Use it to drill down after the detect/decompose tools, not instead of them."""
        msg = w.genie.start_conversation_and_wait(space_id, question)
        out = {"text": None, "sql": None, "columns": None, "rows": None}
        for att in msg.attachments or []:
            if att.text and att.text.content:
                out["text"] = att.text.content
            if att.query:
                out["sql"] = att.query.query
                res = w.genie.get_message_attachment_query_result(
                    space_id, msg.conversation_id, msg.message_id, att.attachment_id
                )
                sr = res.statement_response
                if sr and sr.manifest and sr.result:
                    out["columns"] = [c.name for c in sr.manifest.schema.columns]
                    out["rows"] = (sr.result.data_array or [])[:30]
        return json.dumps(out, default=str, ensure_ascii=False)

    return ask_genie


# --------------------------------------------------------------------------- Managed MCP (preferred when enabled)
async def mcp_tools(settings: Settings, w: WorkspaceClient) -> list[BaseTool]:
    from databricks_langchain import DatabricksMCPServer, DatabricksMultiServerMCPClient

    host = w.config.host.rstrip("/")
    servers = [
        DatabricksMCPServer(name="churn-functions", url=f"{host}/api/2.0/mcp/functions/{settings.catalog}/agent_tools", workspace_client=w),
    ]
    if settings.genie_space_id:
        servers.append(DatabricksMCPServer(name="churn-genie", url=f"{host}/api/2.0/mcp/genie/{settings.genie_space_id}", workspace_client=w))
    tools = await DatabricksMultiServerMCPClient(servers).get_tools()
    # Allowlist: a managed MCP server exposes EVERYTHING in the schema (functions and registered models).
    # Only hand the LLM the tools it is meant to have.
    allowed = {f.replace(".", "__") for f in settings.uc_function_names}
    genie_prefixes = ("query_space_", "poll_response_")
    return [t for t in tools if t.name in allowed or t.name.startswith(genie_prefixes)]


# --------------------------------------------------------------------------- The only write: draft for approval
def initial_status(rollout_mode: str, severity: str) -> str:
    """shadow: never published · gated: a human approves every post · auto: low severity goes straight out."""
    if rollout_mode == "shadow":
        return "SHADOW"
    if rollout_mode == "auto" and severity == "low":
        return "APPROVED"
    return "PROPOSED"


def alert_key(kpi: str, scope: str, period_start: str, direction: str) -> str:
    # Day-level key: the same finding can surface at region and total scope or with different starts:
    # one story per KPI, scope, day and direction.
    return f"{kpi}|{scope}|{period_start[:10]}|{direction}"


def retention_alert_tool(settings: Settings, w: WorkspaceClient, run_id: str | None = None) -> BaseTool:
    warehouse_id = resolve_warehouse(w, settings)

    @tool
    def propose_retention_alert(kpi: str, scope: str, period_start: str, direction: str, severity: str,
                                title: str, body: str, retention_actions_json: str, evidence_json: str) -> str:
        """Propose ONE retention alert (a Slack story for the business channel plus the recommended retention actions).
        It does NOT post anything: it stores a draft that a human must approve (the rollout mode is decided by the
        operator, not by you). Call it only when the user asks to alert/publish, once per non-expected finding.
        Args:
          kpi: account_closures | card_cancellations | complaints | transfers_out_mxn | new_accounts
          scope: region (CDMX, Monterrey, Guadalajara, Puebla, Merida) or ALL
          period_start: episode start as 'YYYY-MM-DD HH:MM:SS'
          direction: spike | drop
          severity: high | medium | low
          title: one-line headline in Spanish with the severity emoji
          body: the Slack story in Spanish mrkdwn (max 8 lines, aggregated numbers only, no PII)
          retention_actions_json: JSON string, e.g. {"offer_id": "O01", "offer": "...", "target_segment": "payroll",
            "customers_high_risk_pct": 31.5, "sample_customer_refs": ["ab12...", "..."], "approval_level": "retention_analyst"}
          evidence_json: JSON string with the numbers used (actual, baseline, pct_change, driver, contribution_pct, event_id)
        """
        if severity not in SEVERITIES:
            return f"REJECTED: severity must be one of {SEVERITIES}"
        if kpi not in KPIS:
            return f"REJECTED: kpi must be one of {KPIS}"
        for name, raw in (("evidence_json", evidence_json), ("retention_actions_json", retention_actions_json)):
            try:
                json.loads(raw)
            except Exception:
                return f"REJECTED: {name} must be valid JSON"
        status = initial_status(settings.rollout_mode, severity)
        key = alert_key(kpi, scope, period_start, direction)
        rows = run_sql(
            w, warehouse_id,
            f"""MERGE INTO {settings.drafts_table} t
                USING (SELECT :alert_key AS alert_key) s ON t.alert_key = s.alert_key
                WHEN NOT MATCHED THEN INSERT
                  (alert_key, created_at, kpi, scope, period_start, severity, title, body, retention_actions, evidence,
                   status, rollout_mode, proposed_by, run_id)
                VALUES (:alert_key, current_timestamp(), :kpi, :scope, CAST(:period_start AS TIMESTAMP), :severity,
                        :title, :body, :retention_actions, :evidence, :status, :rollout_mode, :proposed_by, :run_id)""",
            {"alert_key": key, "kpi": kpi, "scope": scope, "period_start": period_start,
             "severity": severity, "title": title, "body": body, "retention_actions": retention_actions_json,
             "evidence": evidence_json, "status": status, "rollout_mode": settings.rollout_mode,
             "proposed_by": f"churn-watcher/{settings.agent_version}/{settings.prompt_version}",
             "run_id": run_id or datetime.now(timezone.utc).strftime("adhoc-%Y%m%dT%H%M%S")},
        )
        # MERGE returns (num_affected_rows, num_updated_rows, num_deleted_rows, num_inserted_rows)
        inserted = int(rows[0][3]) if rows and len(rows[0]) > 3 and rows[0][3] is not None else None
        if inserted == 0:
            return f"ALREADY_PROPOSED: a draft for {key} already exists (idempotent, nothing changed)."
        return f"DRAFT_CREATED: {key} with status {status} (rollout_mode={settings.rollout_mode})."

    return propose_retention_alert


# --------------------------------------------------------------------------- Assembly
def build_tools(settings: Settings, w: WorkspaceClient, *, include_alerts: bool = True,
                include_knowledge: bool = True, include_genie: bool = True, include_uc: bool = True,
                run_id: str | None = None) -> list[BaseTool]:
    """Sync tool set. With tool_transport="mcp" call it with include_uc=False, include_genie=False and add
    `await mcp_tools(settings, w)` (UC functions + Genie served by Databricks managed MCP)."""
    tools: list[BaseTool] = uc_function_tools(settings, w) if include_uc else []
    if include_knowledge:
        tools.append(knowledge_tool(settings, w))
    if include_genie and settings.genie_space_id:
        tools.append(genie_tool(settings, w))
    if include_alerts:
        tools.append(retention_alert_tool(settings, w, run_id=run_id))
    return tools
