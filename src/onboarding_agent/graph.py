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
import re
from datetime import datetime
from typing import Any, cast

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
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

# Note added to the last user message when an attached KYC image was uploaded by the graph.
KYC_UPLOAD_SUCCESS_NOTE = "[The attached KYC image has been uploaded and the customer record updated.]"

# Note when user attached image but no customer exists yet.
KYC_UPLOAD_NEED_CUSTOMER_NOTE = "[The user attached a KYC image; create a customer first before we can upload it.]"

# Note when upload failed so the model can ask the user to try again.
KYC_UPLOAD_ERROR_NOTE = "[The attached KYC image could not be uploaded; please try again or provide the image in another format.]"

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


def _last_message_has_image(state: State) -> bool:
    """Return True if the last message is from a human and contains an image."""
    messages = state["messages"]
    if not messages:
        return False
    last = messages[-1]
    role = getattr(last, "type", None) or getattr(last, "role", None)
    if role not in ("human", "user"):
        return False
    content = getattr(last, "content", None)
    return _parse_image_from_message_content(content) is not None


def _get_context_from_config(config: RunnableConfig | None) -> Context | None:
    """Extract Context from config (Runtime or dict) for use in routers."""
    if config is None:
        return None
    if hasattr(config, "context"):
        return getattr(config, "context", None)
    if isinstance(config, dict):
        return config.get("context") or (config.get("configurable") or {}).get("context")
    return None


def route_after_start(state: State, config: RunnableConfig | None = None) -> str:
    """Route from START: summarize_if_needed, process_attached_kyc, or call_model."""
    ctx = _get_context_from_config(config)
    if ctx is not None and _should_summarize(state, ctx):
        return "summarize_if_needed"
    if _last_message_has_image(state):
        return "process_attached_kyc"
    return "call_model"


def route_after_summarize(state: State, config: RunnableConfig | None = None) -> str:
    """Route after summarize_if_needed: process_attached_kyc or call_model."""
    if _last_message_has_image(state):
        return "process_attached_kyc"
    return "call_model"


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


def _filename_from_mime(mime_type: str) -> str:
    """Derive a filename from MIME type (e.g. image/jpeg -> passport.jpg)."""
    if not mime_type:
        return "passport.jpg"
    m = mime_type.strip().lower()
    if "png" in m:
        return "passport.png"
    if "webp" in m:
        return "passport.webp"
    if "gif" in m:
        return "passport.gif"
    return "passport.jpg"


def _parse_image_from_message_content(content: Any) -> tuple[str, str] | None:
    """Parse the first image from message content (list of parts). Return (base64_str, filename) or None.

    Supports:
    - OpenAI-style: {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}
    - Standard: {"type": "image", "base64": "...", "mime_type": "image/jpeg"}
    - Standard: {"type": "image", "url": "data:image/...;base64,..."}
    """
    if not isinstance(content, list):
        return None
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        # image_url (OpenAI): url can be data:image/xxx;base64,<payload>
        if part_type == "image_url":
            image_url = part.get("image_url")
            if isinstance(image_url, dict):
                url = image_url.get("url") or ""
            else:
                url = str(image_url) if image_url else ""
            if url.startswith("data:image/") and ";base64," in url:
                match = re.match(r"data:image/([^;]+);base64,(.+)", url, re.DOTALL)
                if match:
                    mime_part = match.group(1).strip().lower()
                    mime_type = f"image/{mime_part}" if not mime_part.startswith("image/") else mime_part
                    base64_str = match.group(2).strip()
                    if base64_str:
                        return base64_str, _filename_from_mime(mime_type)
        # Standard image block: base64 + mime_type, or url (data URL)
        if part_type == "image":
            base64_str = part.get("base64")
            mime_type = part.get("mime_type") or "image/jpeg"
            if base64_str:
                return str(base64_str).strip(), _filename_from_mime(mime_type)
            url = part.get("url") or ""
            if url.startswith("data:image/") and ";base64," in url:
                match = re.match(r"data:image/([^;]+);base64,(.+)", url, re.DOTALL)
                if match:
                    mime_part = match.group(1).strip().lower()
                    mime_type = f"image/{mime_part}" if not mime_part.startswith("image/") else mime_part
                    base64_str = match.group(2).strip()
                    if base64_str:
                        return base64_str, _filename_from_mime(mime_type)
    return None


def _text_from_content_parts(content: Any) -> str:
    """Extract text from message content (list of parts). Non-text parts are skipped."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(block.get("text") or "")
            elif "text" in block:
                parts.append(block["text"])
        else:
            parts.append(str(block))
    return " ".join(p for p in parts if p).strip()


async def process_attached_kyc(state: State, runtime: Runtime[Context]) -> dict:
    """If the last user message contains an inline KYC image, upload it and replace the message with a text note."""
    messages = list(state["messages"])
    if not messages:
        return {}
    last = messages[-1]
    role = getattr(last, "type", None) or getattr(last, "role", None)
    if role != "human" and role != "user":
        return {}
    content = getattr(last, "content", None)
    parsed = _parse_image_from_message_content(content)
    if not parsed:
        return {}
    base64_str, filename = parsed
    ctx = runtime.context
    customer_id = (ctx.customer_id or "").strip()
    text_only = _text_from_content_parts(content)
    if not customer_id:
        note = f"\n\n{KYC_UPLOAD_NEED_CUSTOMER_NOTE}"
        new_content = (text_only + note).strip() if text_only else KYC_UPLOAD_NEED_CUSTOMER_NOTE
        new_last = HumanMessage(content=new_content)
        return {"messages": [*messages[:-1], new_last]}
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    if not api_base_url or not api_key:
        return {}
    result = await tools.upload_kyc_file(
        api_base_url,
        api_key,
        user_id,
        customer_id,
        base64_str,
        filename,
        kyc_id_number=None,
    )
    if result.startswith("Error:") or result.startswith("API error"):
        note = f"\n\n{KYC_UPLOAD_ERROR_NOTE}"
        new_content = (text_only + note).strip() if text_only else KYC_UPLOAD_ERROR_NOTE
        new_last = HumanMessage(content=new_content)
        return {"messages": [*messages[:-1], new_last]}
    success_note = f"\n\n{KYC_UPLOAD_SUCCESS_NOTE}"
    new_content = (text_only + success_note).strip() if text_only else KYC_UPLOAD_SUCCESS_NOTE
    new_last = HumanMessage(content=new_content)
    return {"messages": [*messages[:-1], new_last]}


async def summarize_if_needed(state: State, runtime: Runtime[Context]) -> dict:
    """If trigger is met, summarize older messages and replace them in state."""
    ctx = runtime.context
    if not _should_summarize(state, ctx):
        return {}
    messages = list(state["messages"])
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
    if state["messages"]:
        last_content = getattr(state["messages"][-1], "content", "") or ""
        query = str(last_content) if last_content else ctx.user_id
        store_context = await _build_store_context(runtime, query)
    sys = system_prompt.format(
        user_info=user_info + store_context, time=datetime.now().isoformat()
    )
    messages = state["messages"]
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
    msg = state["messages"][-1]
    if getattr(msg, "tool_calls", None):
        return "execute_tools"
    return END


tool_node = ToolNode(ONBOARDING_TOOLS)

# RetryPolicy for nodes that call external services (LLM, HTTP); handles transient failures.
_summarize_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)
_call_model_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)
_tools_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)

_process_attached_kyc_retry = RetryPolicy(max_attempts=3, initial_interval=1.0)

builder = StateGraph(State, context_schema=Context)
builder.add_node("summarize_if_needed", summarize_if_needed, retry_policy=_summarize_retry)
builder.add_node("process_attached_kyc", process_attached_kyc, retry_policy=_process_attached_kyc_retry)
builder.add_node("call_model", call_model, retry_policy=_call_model_retry)
builder.add_conditional_edges(
    START,
    route_after_start,
    ["summarize_if_needed", "process_attached_kyc", "call_model"],
)
builder.add_conditional_edges(
    "summarize_if_needed",
    route_after_summarize,
    ["process_attached_kyc", "call_model"],
)
builder.add_edge("process_attached_kyc", "call_model")
builder.add_node("execute_tools", tool_node, retry_policy=_tools_retry)
builder.add_conditional_edges("call_model", route_message, ["execute_tools", END])
builder.add_edge("execute_tools", "call_model")
# With LangGraph API / langgraph dev, persistence is handled by the platform; do not pass a custom
# checkpointer here. For standalone use (e.g. tests), compile with a checkpointer to enable durable
# execution: builder.compile(checkpointer=InMemorySaver()) or use mongodb_checkpointer().
graph = builder.compile()
graph.name = "OnboardingAgent"


__all__ = ["graph", "builder"]
