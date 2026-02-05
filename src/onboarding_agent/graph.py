"""Graph for insurance customer onboarding.

Aligns with LangGraph Workflows/agents (agent pattern: LLM + tools loop) and Thinking in LangGraph
(discrete nodes, raw state, error-handling table). See:
- Graph API (state, nodes, edges): https://docs.langchain.com/langgraph/graph-api
- Workflows and agents: https://docs.langchain.com/langgraph/workflows-agents
- Thinking in LangGraph: https://docs.langchain.com/langgraph/thinking-in-langgraph

Discrete nodes: summarize_if_needed, call_model, execute_tools. State holds messages only; prompts
are built in nodes. Checkpointer omitted for LangGraph API; use
builder.compile(checkpointer=...) or mongodb_checkpointer() for standalone durable execution.
Callers can pass recursion_limit in config (top-level key) to cap steps per run; default is 1000.

Error-handling strategy (Thinking in LangGraph):
- Transient (network, rate limits): retry via RetryPolicy on summarize_if_needed, call_model, and execute_tools.
- LLM-recoverable (tool failures, parsing): tools return error strings → tool results → loop to call_model; summarization uses fallback text on LLM failure.
- User-fixable (missing info): handled by prompt/context and tool error messages; no interrupt().
  Adding interrupt() for human-in-the-loop would require compiling with a checkpointer (see README).
  See [Interrupts](https://docs.langchain.com/langgraph/interrupts) for human-in-the-loop patterns.
- Unexpected: let exceptions bubble for debugging.
"""

import logging
from datetime import datetime
from typing import Any, cast

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import RetryPolicy, interrupt

from onboarding_agent import hitl, prompts, tools, utils
from onboarding_agent.context import Context
from onboarding_agent.state import State

logger = logging.getLogger(__name__)

ONBOARDING_TOOLS = [
    tools.get_customer,
    tools.get_customer_products,
    tools.create_customer,
    tools.update_customer,
    tools.upload_kyc_document,
    tools.upload_proposal_document,
    tools.send_preview_email,
    tools.upload_signature,
    tools.send_to_underwriting,
    tools.proceed_to_payment,
    tools.send_payment_link_email,
    tools.complete_payment,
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
            "Customer already exists. Call get_customer to load context, then use that data to align your questions: "
            "ask only for what is still missing for the current step; do not re-ask for fields already in the record or in the conversation."
        )
        parts.append(
            "You may use get_customer, update_customer, and other tools as needed. "
            "Complete Steps 1-6 in order: customer details -> needs -> plan/premium -> proposal form -> "
            "(optional Send Preview) -> declaration (e-signature) -> confirmation (underwriting / payment / payment link)."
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
    """Return tools to bind; filter by customer_id presence, then by context.enabled_tools when set.

    When no customer_id is set, only create_customer, get_customer_products, and generate_image
    are exposed. Image generation is always allowed regardless of customer state."""
    ctx = runtime.context
    customer_id = (ctx.customer_id or "").strip()
    # When no customer_id, expose create_customer, get_customer_products, and generate_image (no get_customer/update_customer)
    if not customer_id:
        allowed = [tools.create_customer, tools.get_customer_products, tools.generate_image]
    else:
        allowed = [t for t in ONBOARDING_TOOLS if t != tools.create_customer]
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
    messages = state["messages"]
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


def _get_context_from_config(config: RunnableConfig | None) -> Context | None:
    """Extract Context from config (Runtime or dict) for use in routers."""
    if config is None:
        return None
    if hasattr(config, "context"):
        return getattr(config, "context", None)
    if isinstance(config, dict):
        return config.get("context") or (config.get("configurable") or {}).get("context")
    return None


def extract_user_image(state: State) -> dict:
    """If the last message is a HumanMessage with an image, write it to temp_uploads and set last_user_image_path and last_user_image_mime."""
    messages = state.get("messages") or []
    if not messages:
        return {"last_user_image_path": None, "last_user_image_mime": None}
    last = messages[-1]
    if not isinstance(last, HumanMessage):
        return {"last_user_image_path": None, "last_user_image_mime": None}
    path, mime = utils.write_image_from_message(last)
    return {"last_user_image_path": path, "last_user_image_mime": mime}


def route_after_start(state: State, config: RunnableConfig | None = None) -> str:
    """Route from START: summarize_if_needed or call_model. Images go to call_model; model decides when to upload KYC."""
    ctx = _get_context_from_config(config)
    if ctx is not None and _should_summarize(state, ctx):
        return "summarize_if_needed"
    return "call_model"


async def summarize_if_needed(state: State, runtime: Runtime[Context]) -> dict:
    """If trigger is met, summarize older messages and replace them in state."""
    ctx = runtime.context
    if not _should_summarize(state, ctx):
        return {}
    messages = list(state["messages"])
    keep = max(1, ctx.summarization_keep_messages)
    cutoff = utils.find_cutoff_index(messages, keep)
    if cutoff <= 0:
        return {}
    to_summarize = messages[:cutoff]
    preserved = messages[cutoff:]
    text_to_summarize = utils.format_messages_for_summary(to_summarize)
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


def _build_conversation_context(state: State) -> str:
    """Build a short reminder and progress hint when messages exist."""
    messages = state.get("messages") or []
    if not messages:
        return ""
    base = (
        "Reminder: When a customer exists (Customer ID set), call get_customer to load context. "
        "Use the returned data (fullName, emailId, mobileNumber, dob, gender, personal.title, status, etc.) to align your questions: "
        "ask only for what is still missing for the current step; do not re-ask for fields already in the record. "
        "Use any details the user has already provided in this conversation when calling tools; do not ask for them again. "
        "Prefer inferring title from name or stored data when possible. "
    )
    progress_hint = (
        "After get_customer (or from conversation), identify the current step and what is still needed; "
        "then ask one clear question or a small grouped ask for the next missing piece(s) only."
    )
    return base + progress_hint


def _is_first_turn(state: State) -> bool:
    """Return True if this is the first user message (exactly one message and it is from the user)."""
    messages = state.get("messages") or []
    if len(messages) != 1:
        return False
    return isinstance(messages[0], HumanMessage)


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Invoke the LLM with onboarding tools."""
    ctx = runtime.context
    model = ctx.model
    system_prompt = ctx.system_prompt
    user_info = _build_user_info(runtime)
    store_context = ""
    if state["messages"]:
        last_content = getattr(state["messages"][-1], "content", "") or ""
        query = str(last_content) if last_content else ctx.user_id
        store_context = await _build_store_context(runtime, query)
    conversation_context = _build_conversation_context(state)
    sys = system_prompt.format(
        user_info=user_info + store_context,
        conversation_context=conversation_context,
        date=datetime.now().strftime("%Y-%m-%d"),
        time=datetime.now().isoformat(),
    )
    if _is_first_turn(state):
        sys += (
            "\n\nThis is the first message. Keep the greeting to one short, friendly paragraph. "
            "Then ask for exactly one thing to start (e.g. full name, or 'Ready to start? What's your full name?'). "
            "Do not list all six steps in detail; a brief mention (e.g. 'we'll go through a few steps together') is enough."
        )
    path = state.get("last_user_image_path")
    mime = state.get("last_user_image_mime")
    if path:
        sys += (
            "\n\nThe user has attached an image. The file is available at the following path. "
            "When calling upload_kyc_document, upload_proposal_document, or upload_signature, use this path as the file_path argument: "
            + path
        )
    messages = state["messages"]
    if ctx.max_messages and ctx.max_messages > 0 and len(messages) > ctx.max_messages:
        messages = list(messages[-ctx.max_messages :])
        logger.debug(
            "Trimmed to last %s messages (max_messages=%s)",
            len(messages),
            ctx.max_messages,
        )
    # First turn with image: pass same multimodal message with fixed MIME so the LLM can analyze and call the tool.
    # Other messages or later turns: replace image with text note so we never resend wrong-MIME image bytes.
    sanitized = []
    image_note = (
        "[User attached an image; the file path is provided in the system message.]"
        if path
        else "[User attached an image.]"
    )
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage):
            has_image = utils.message_has_image(m)
            is_last = i == len(messages) - 1
            if path and mime and is_last and has_image:
                m = utils.fix_message_image_mime(m, mime)
            elif has_image:
                m = utils.replace_message_image_with_text_note(m, image_note)
        sanitized.append(m)
    messages_for_llm = sanitized
    tools_to_bind = _tools_for_context(runtime)
    llm = utils.load_chat_model(model)
    system_msg = SystemMessage(content=sys)
    msg = await llm.bind_tools(tools_to_bind).ainvoke(
        [system_msg, *messages_for_llm]
    )
    return {
        "messages": [msg],
        "last_user_image_path": None,
        "last_user_image_mime": None,
        "hitl_gate_next": None,
    }


def route_message(state: State):
    """Route based on presence of tool calls: to hitl_gate (then execute_tools or call_model) or END."""
    msg = state["messages"][-1]
    if getattr(msg, "tool_calls", None):
        return "hitl_gate"
    return END


def _tool_by_name() -> dict[str, Any]:
    """Map tool name to tool callable for HITL execution."""
    out = {}
    for t in ONBOARDING_TOOLS:
        name = getattr(t, "name", None) or getattr(t, "__name__", "")
        if name:
            out[name] = t
    return out


async def hitl_gate(state: State, runtime: Runtime[Context]) -> dict:
    """Run between call_model and execute_tools: interrupt if any tool call requires approval, else pass through.

    When context.hitl_tools is None or {}, no tools require approval (HITL disabled; flow is non-blocking).
    When resuming after interrupt(), process decisions, execute approved/edited tools, append ToolMessages,
    and set hitl_gate_next so we route to call_model instead of execute_tools.
    """
    from langchain_core.runnables import RunnableConfig

    ctx = runtime.context
    # None or {} = HITL disabled; non-empty dict = use as policy (enable HITL for those tools)
    policy = ctx.hitl_tools if ctx.hitl_tools is not None else {}
    if policy == {}:
        return {}
    messages = state.get("messages") or []
    if not messages:
        return {}
    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []
    if not tool_calls:
        return {}
    requiring = hitl.get_tool_calls_requiring_approval(tool_calls, policy)
    if not requiring:
        return {}
    payload = hitl.build_hitl_interrupt_payload(tool_calls, policy)
    decisions = interrupt(payload)
    if not isinstance(decisions, list):
        decisions = [decisions] if decisions is not None else []
    reject_messages, to_execute = hitl.process_hitl_resume(tool_calls, decisions, policy)
    name_to_tool = _tool_by_name()
    config = RunnableConfig(configurable={"context": ctx})
    executed_messages = []
    for item in to_execute:
        tool_call_id = item.get("id", "")
        name = item.get("name", "")
        args = item.get("args") or {}
        tool_fn = name_to_tool.get(name)
        if not tool_fn:
            executed_messages.append(
                ToolMessage(content=f"Error: Unknown tool {name!r}.", tool_call_id=tool_call_id)
            )
            continue
        try:
            # Build ToolRuntime so tools receive context (api_base_url, etc.) as in ToolNode.
            tool_runtime = ToolRuntime(
                state=state,
                tool_call_id=tool_call_id,
                config=config,
                context=ctx,
                store=getattr(runtime, "store", None),
                stream_writer=getattr(runtime, "stream_writer", None),
            )
            result = await tool_fn.ainvoke({"runtime": tool_runtime, **args}, config=config)
            content = result if isinstance(result, str) else str(result)
        except Exception as e:
            content = f"Error: {e!s}"
        executed_messages.append(ToolMessage(content=content, tool_call_id=tool_call_id))
    new_messages = list(reject_messages) + list(executed_messages)
    return {"messages": new_messages, "hitl_gate_next": "call_model"}


def route_after_hitl(state: State) -> str:
    """Route from hitl_gate: to call_model if we just resumed (hitl_gate_next set), else execute_tools."""
    if state.get("hitl_gate_next") == "call_model":
        return "call_model"
    return "execute_tools"


tool_node = ToolNode(ONBOARDING_TOOLS)

# RetryPolicy for nodes that call external services (LLM, HTTP); handles transient failures.
_summarize_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)
_call_model_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)
_tools_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)

builder = StateGraph(State, context_schema=Context)
builder.add_node("extract_user_image", extract_user_image)
builder.add_node("summarize_if_needed", summarize_if_needed, retry_policy=_summarize_retry)
builder.add_node("call_model", call_model, retry_policy=_call_model_retry)
builder.add_edge(START, "extract_user_image")
builder.add_conditional_edges(
    "extract_user_image",
    route_after_start,
    ["summarize_if_needed", "call_model"],
)
builder.add_edge("summarize_if_needed", "call_model")
builder.add_node("hitl_gate", hitl_gate)
builder.add_node("execute_tools", tool_node, retry_policy=_tools_retry)
builder.add_conditional_edges("call_model", route_message, ["hitl_gate", END])
builder.add_conditional_edges("hitl_gate", route_after_hitl, ["execute_tools", "call_model"])
builder.add_edge("execute_tools", "call_model")
# With LangGraph API / langgraph dev, persistence is handled by the platform; do not pass a custom
# checkpointer here. For standalone use (e.g. tests), compile with a checkpointer to enable durable
# execution: builder.compile(checkpointer=InMemorySaver()) or use mongodb_checkpointer().
graph = builder.compile()
graph.name = "OnboardingAgent"


__all__ = ["graph", "builder"]
