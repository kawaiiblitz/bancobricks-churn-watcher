"""Churn Watcher (BancoBricks) as an MLflow ResponsesAgent (Path B: Model Serving via agents.deploy()).

Models-from-code: MLflow logs THIS FILE (plus code_paths=[churn_watcher_core]) instead of pickling an
object. At serving time MLflow imports the file and uses the object passed to mlflow.models.set_model().

Configuration comes from environment variables (see churn_watcher_core/config.py); agents.deploy()
sets them on the endpoint with environment_vars=...
Optional memory: set CHURN_WATCHER_LAKEBASE_INSTANCE to persist conversation threads in Lakebase
(databricks_langchain.CheckpointSaver) and pass custom_inputs={"thread_id": "..."}.

Rollout mode (shadow | gated | auto) is an operator decision. A trusted caller (the daily job, which
loads the registered model itself) may pass custom_inputs={"rollout_mode": ...} only when the process
has CHURN_WATCHER_ALLOW_ROLLOUT_OVERRIDE=true. The public serving endpoint never sets it, so endpoint
callers cannot escalate a run to "auto".
"""
from __future__ import annotations

import os
import uuid
from typing import Generator

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    output_to_responses_items_stream,
    to_chat_completions_input,
)

from dataclasses import replace

from churn_watcher_core import MAX_STEPS, Settings, build_graph, build_tools, make_llm, system_prompt
from churn_watcher_core.config import ROLLOUT_MODES

mlflow.langchain.autolog()


class ChurnWatcherAgent(ResponsesAgent):
    def __init__(self, settings: Settings | None = None):
        self._settings = settings
        self._graphs: dict[str, object] = {}
        self._checkpointer = None

    def _rollout_mode(self, request: ResponsesAgentRequest, base: Settings) -> str:
        requested = (request.custom_inputs or {}).get("rollout_mode")
        allowed = os.getenv("CHURN_WATCHER_ALLOW_ROLLOUT_OVERRIDE", "false").lower() == "true"
        if requested and allowed and requested in ROLLOUT_MODES:
            return requested
        return base.rollout_mode

    # Built lazily (and once per rollout mode): at log time MLflow only imports the file, no credentials needed.
    def _ensure(self, request: ResponsesAgentRequest):
        base = self._settings or Settings()
        mode = self._rollout_mode(request, base)
        if mode not in self._graphs:
            s = replace(base, rollout_mode=mode)
            w = WorkspaceClient()
            run_id = (request.custom_inputs or {}).get("run_id")
            tools = build_tools(s, w, run_id=run_id)
            llm = make_llm(s.llm_endpoint, w)
            instance = os.getenv("CHURN_WATCHER_LAKEBASE_INSTANCE")
            if instance and self._checkpointer is None:
                from databricks_langchain import CheckpointSaver

                self._checkpointer = CheckpointSaver(instance_name=instance, workspace_client=w)
                self._checkpointer.setup()
            self._graphs[mode] = build_graph(
                llm, tools,
                system_prompt(s.prompt_version, as_of_date=s.as_of_date, data_end_date=s.data_end_date),
                checkpointer=self._checkpointer,
            )
        return self._graphs[mode]

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        outputs = [e.item for e in self.predict_stream(request) if e.type == "response.output_item.done"]
        return ResponsesAgentResponse(output=outputs, custom_outputs=request.custom_inputs)

    def predict_stream(self, request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        graph = self._ensure(request)
        messages = to_chat_completions_input([m.model_dump() for m in request.input])
        config = {"recursion_limit": MAX_STEPS}
        if self._checkpointer is not None:
            thread_id = (request.custom_inputs or {}).get("thread_id") or str(uuid.uuid4())
            config["configurable"] = {"thread_id": thread_id}
        for event in graph.stream({"messages": messages}, config, stream_mode=["updates"]):
            _, update = event
            for node_data in update.values():
                if node_data and node_data.get("messages"):
                    yield from output_to_responses_items_stream(node_data["messages"])


AGENT = ChurnWatcherAgent()
mlflow.models.set_model(AGENT)
