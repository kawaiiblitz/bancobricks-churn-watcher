"""Runtime settings for the Churn Watcher agent (BancoBricks, fictional bank).

Every value can come from an environment variable so the same core runs in:
  * a notebook (workshop demos),
  * the Agent Bricks App (Path A, env set in app.yaml / .env),
  * the Model Serving endpoint (Path B, env set by agents.deploy(environment_vars=...)).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

ROLLOUT_MODES = ("shadow", "gated", "auto")


@dataclass(frozen=True)
class Settings:
    catalog: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_CATALOG", "bancobricks_agents"))
    warehouse_id: str | None = field(default_factory=lambda: os.getenv("CHURN_WATCHER_WAREHOUSE_ID"))
    genie_space_id: str | None = field(default_factory=lambda: os.getenv("CHURN_WATCHER_GENIE_SPACE_ID"))
    vs_index: str | None = field(default_factory=lambda: os.getenv("CHURN_WATCHER_VS_INDEX"))
    # LLM: a serving endpoint name (Path B) or a system.ai.* model service via AI Gateway (Path A).
    llm_endpoint: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_LLM", "databricks-claude-sonnet-5"))
    # The workshop data ends on 2026-12-07; "today" is pinned so the demo is reproducible.
    as_of_date: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_AS_OF", "2026-12-08"))
    data_end_date: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_DATA_END", "2026-12-07"))
    # Rollout is decided by the operator (job parameter / env), never by the LLM.
    rollout_mode: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_ROLLOUT_MODE", "shadow"))
    prompt_version: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_PROMPT_VERSION", "v2"))
    agent_version: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_AGENT_VERSION", "dev"))
    # "uc" = UCFunctionToolkit + SDK Genie tool, "mcp" = Databricks managed MCP servers.
    tool_transport: str = field(default_factory=lambda: os.getenv("CHURN_WATCHER_TOOL_TRANSPORT", "uc"))

    def __post_init__(self):
        if self.rollout_mode not in ROLLOUT_MODES:
            raise ValueError(f"rollout_mode must be one of {ROLLOUT_MODES}, got {self.rollout_mode!r}")

    @property
    def tools_schema(self) -> str:
        return f"{self.catalog}.agent_tools"

    @property
    def uc_function_names(self) -> list[str]:
        return [
            f"{self.tools_schema}.detect_churn_anomalies",
            f"{self.tools_schema}.decompose_churn_change",
            f"{self.tools_schema}.get_business_context",
            f"{self.tools_schema}.get_at_risk_customers",
        ]

    @property
    def drafts_table(self) -> str:
        return f"{self.tools_schema}.alert_drafts"

    @property
    def knowledge_index(self) -> str:
        return self.vs_index or f"{self.catalog}.bb_gold.knowledge_index"
