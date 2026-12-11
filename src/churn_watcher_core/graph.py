"""The Churn Watcher LangGraph: an explicit agent <-> tools loop.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END

Kept explicit (instead of a prebuilt agent) because the workshop teaches each piece:
state, the model node, the tool node and the conditional edge.
"""
from __future__ import annotations

from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

MAX_STEPS = 60  # recursion limit: agent+tool hops per question (the daily scan with 4 alerts needs ~40)


def make_llm(endpoint: str, workspace_client: Any = None) -> BaseChatModel:
    """`system.ai.*` names are Unity Catalog model services reached through the Unity AI Gateway
    (declare them with mlflow.models.resources.DatabricksUCModelService); anything else is a
    classic Model Serving endpoint name (e.g. databricks-claude-sonnet-5)."""
    from databricks_langchain import ChatDatabricks

    kwargs = {"workspace_client": workspace_client} if workspace_client is not None else {}
    if endpoint.startswith("system.ai."):
        return ChatDatabricks(endpoint=endpoint, use_ai_gateway=True, **kwargs)
    return ChatDatabricks(endpoint=endpoint, **kwargs)


class WatcherState(TypedDict):
    # add_messages = reducer: each node returns new messages and LangGraph appends them.
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph(llm: BaseChatModel, tools: Sequence[BaseTool], system_prompt: str,
                *, checkpointer: Any = None, store: Any = None):
    llm_with_tools = llm.bind_tools(list(tools))

    def agent(state: WatcherState) -> dict:
        response = llm_with_tools.invoke([SystemMessage(content=system_prompt), *state["messages"]])
        return {"messages": [response]}

    async def aagent(state: WatcherState) -> dict:
        response = await llm_with_tools.ainvoke([SystemMessage(content=system_prompt), *state["messages"]])
        return {"messages": [response]}

    def route(state: WatcherState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    from langchain_core.runnables import RunnableLambda

    g = StateGraph(WatcherState)
    g.add_node("agent", RunnableLambda(agent, afunc=aagent))
    g.add_node("tools", ToolNode(list(tools), handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer, store=store)
