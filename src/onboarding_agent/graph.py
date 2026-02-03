"""Graph for insurance customer onboarding.

Aligns with LangGraph Thinking in LangGraph and Workflows/agents: agent pattern (LLM + tools loop),
discrete nodes (summarize_if_needed, call_model, execute_tools), raw state (messages only; prompts
built in nodes), and the error table below. Checkpointer omitted for LangGraph API; use
builder.compile(checkpointer=...) or mongodb_checkpointer() for standalone durable execution.

Error-handling strategy (Thinking in LangGraph):
- Transient (network, rate limits): retry via RetryPolicy on summarize_if_needed and execute_tools.
- LLM-recoverable (tool failures, parsing): tools return error strings → tool results → loop to call_model; summarization uses fallback text on LLM failure.
- User-fixable (missing info): not used; missing customer_id handled by config/prompt; optional interrupt() later if needed.
- Unexpected: let exceptions bubble for debugging.
"""

import logging
from datetime import datetime
from typing import cast

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import RetryPolicy

from onboarding_agent import prompts, tools, utils
from onboarding_agent.context import Context
from onboarding_agent.state import State

logger = logging.getLogger(__name__)

ONBOARDING_TOOLS = [
    tools.get_customer,
    tools.get_customer_products,
    tools.create_customer,
    tools.update_customer,
    tools.upload_kyc_document,
    tools.generate_image,
]


def _build_user_info(runtime: Runtime[Context]) -> str:
    """Build user_info snippet for the system prompt from runtime context."""
    ctx = runtime.context
    parts = [f"Current user ID: {ctx.user_id}."]
    customer_id = (ctx.customer_id or "").strip()
    if customer_id:
        parts.append(f"Customer ID (from config): {customer_id}.")
        parts.append(
            "Customer already exists; you may use get_customer, update_customer, and other tools as needed."
        )
        parts.append(
            "Before suggesting products, ensure passport/IC upload and occupation, "
            "priority based on needs, and risk profile are collected (use get_customer to check)."
        )
    else:
        parts.append(
            "No customer is linked yet. You must create a customer first using the "
            "create_customer tool. Do not call get_customer or update_customer until a customer has been created. "
            "Do not attempt file upload (upload_kyc_document) until a customer has been created."
        )
    return " ".join(parts).strip() or ""


def _tools_for_context(runtime: Runtime[Context]) -> list:
    """Return tools to bind; filter by customer_id presence, then by context.enabled_tools when set."""
    ctx = runtime.context
    customer_id = (ctx.customer_id or "").strip()
    # When no customer_id, only expose create_customer and get_customer_products (no get_customer/update_customer)
    if not customer_id:
        allowed = [tools.create_customer, tools.get_customer_products]
    else:
        allowed = list(ONBOARDING_TOOLS)
    if not ctx.enabled_tools:
        return allowed
    names = set(ctx.enabled_tools)
    return [
        t
        for t in allowed
        if getattr(t, "name", getattr(t, "__name__", "")) in names
    ]


def _should_summarize(state: State, ctx: Context) -> bool:
    """Return True if summarization is configured and trigger is met."""
    if ctx.summarization_trigger_messages is None and ctx.summarization_trigger_tokens is None:
        return False
    messages = state.messages
    if not messages:
        return False
    if ctx.summarization_trigger_messages is not None and len(messages) >= ctx.summarization_trigger_messages:
        return True
    if ctx.summarization_trigger_tokens is not None:
        try:
            total = count_tokens_approximately(messages)
            if total >= ctx.summarization_trigger_tokens:
                return True
        except Exception:
            pass
    return False


def _find_cutoff_index(messages: list, keep: int) -> int:
    """Index at which to split: messages[:cutoff] summarized, messages[cutoff:] kept."""
    if len(messages) <= keep:
        return 0
    return len(messages) - keep


def _format_messages_for_summary(messages: list) -> str:
    """Format message list as text for the summary prompt."""
    lines = []
    for m in messages:
        role = getattr(m, "type", "message") or getattr(m, "role", "unknown")
        content = getattr(m, "content", "") or ""
        if isinstance(content, list):
            content = " ".join(
                str(block.get("text", block)) if isinstance(block, dict) else str(block)
                for block in content
            )
        lines.append(f"[{role}]: {content}")
    return "\n".join(lines)


async def summarize_if_needed(state: State, runtime: Runtime[Context]) -> dict:
    """If trigger is met, summarize older messages and replace them in state."""
    ctx = runtime.context
    if not _should_summarize(state, ctx):
        return {}
    messages = list(state.messages)
    keep = max(1, ctx.summarization_keep_messages)
    cutoff = _find_cutoff_index(messages, keep)
    if cutoff <= 0:
        return {}
    to_summarize = messages[:cutoff]
    preserved = messages[cutoff:]
    text_to_summarize = _format_messages_for_summary(to_summarize)
    summary_prompt = prompts.SUMMARY_PROMPT.format(messages=text_to_summarize)
    model_name = ctx.summarization_model or ctx.model
    llm = utils.load_chat_model(model_name)
    try:
        response = await llm.ainvoke([HumanMessage(content=summary_prompt)])
        summary_text = (response.content or "").strip() if hasattr(response, "content") else str(response).strip()
    except Exception as e:
        logger.warning("Summarization LLM call failed: %s", e)
        summary_text = "Conversation summary could not be generated."
    summary_msg = HumanMessage(
        content=f"Here is a summary of the conversation to date:\n\n{summary_text}"
    )
    new_messages = [
        RemoveMessage(id=REMOVE_ALL_MESSAGES),
        summary_msg,
        *preserved,
    ]
    return {"messages": new_messages}


async def _build_store_context(runtime: Runtime[Context], query: str) -> str:
    """Retrieve relevant long-term onboarding data from the store, if available."""
    store = getattr(runtime, "store", None)
    if store is None:
        return ""
    ctx = runtime.context
    namespace = ("onboarding", ctx.user_id)
    try:
        items = await cast(BaseStore, store).asearch(
            namespace,
            query=query,
            limit=5,
        )
    except Exception:
        return ""
    if not items:
        return ""
    lines = [
        f"- {item.value.get('text', item.value) if isinstance(item.value, dict) else item.value}"
        for item in items
    ]
    return "\nPrior onboarding context (if relevant):\n" + "\n".join(lines)


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Invoke the LLM with onboarding tools."""
    ctx = runtime.context
    model = ctx.model
    system_prompt = ctx.system_prompt
    user_info = _build_user_info(runtime)
    store_context = ""
    if state.messages:
        last_content = getattr(state.messages[-1], "content", "") or ""
        query = str(last_content) if last_content else ctx.user_id
        store_context = await _build_store_context(runtime, query)
    sys = system_prompt.format(
        user_info=user_info + store_context, time=datetime.now().isoformat()
    )
    messages = state.messages
    if ctx.max_messages and ctx.max_messages > 0 and len(messages) > ctx.max_messages:
        messages = list(messages[-ctx.max_messages :])
        logger.debug(
            "Trimmed to last %s messages (max_messages=%s)",
            len(messages),
            ctx.max_messages,
        )
    tools_to_bind = _tools_for_context(runtime)
    llm = utils.load_chat_model(model)
    system_msg = SystemMessage(content=sys)
    msg = await llm.bind_tools(tools_to_bind).ainvoke(
        [system_msg, *messages]
    )
    return {"messages": [msg]}


def route_message(state: State):
    """Route based on presence of tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        return "execute_tools"
    return END


tool_node = ToolNode(ONBOARDING_TOOLS)

# RetryPolicy for nodes that call external services (LLM, HTTP); handles transient failures.
_summarize_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)
_tools_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)

builder = StateGraph(State, context_schema=Context)
builder.add_node("summarize_if_needed", summarize_if_needed, retry_policy=_summarize_retry)
builder.add_node("call_model", call_model)
builder.add_edge(START, "summarize_if_needed")
builder.add_edge("summarize_if_needed", "call_model")
builder.add_node("execute_tools", tool_node, retry_policy=_tools_retry)
builder.add_conditional_edges("call_model", route_message, ["execute_tools", END])
builder.add_edge("execute_tools", "summarize_if_needed")
# With LangGraph API / langgraph dev, persistence is handled by the platform; do not pass a custom
# checkpointer here. For standalone use (e.g. tests), compile with a checkpointer to enable durable
# execution: builder.compile(checkpointer=InMemorySaver()) or use mongodb_checkpointer().
graph = builder.compile()
graph.name = "OnboardingAgent"


__all__ = ["graph", "builder"]
