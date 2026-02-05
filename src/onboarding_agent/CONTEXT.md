# Context engineering (onboarding agent)

This document describes what context is passed where in the onboarding agent and how it is configured. It aligns with the [LangChain context engineering](https://docs.langchain.com/oss/javascript/langchain/context-engineering) concepts: **model context**, **tool context**, and **life-cycle context**.

## Data sources

| Source | Scope | Used for |
|--------|--------|----------|
| **Runtime context** | Conversation-scoped | User ID, customer ID, model, API base URL, API key, app origin, message limits, tool filters, summarization settings, optional Accept-Language. |
| **State** | Conversation-scoped | Messages (conversation history), last user image path/MIME for attachments. |
| **Store** | Cross-conversation | Long-term onboarding context; semantic search over `("onboarding", user_id)` injects prior context into the system prompt. |

## Model context

What goes into each LLM call.

- **System prompt**: Built in `call_model` from:
  - `ctx.system_prompt` (base instructions)
  - `user_info`: from runtime context (user_id, customer_id, and step hints)
  - `store_context`: from store search using the last user message (or user_id) as query
  - `conversation_context`: short reminder from state (reuse provided details, ask only for what is still needed)
  - First-turn hint when there is exactly one user message
  - Image path hint when the user attached an image
- **Messages**: From state; optionally trimmed to last `max_messages` (transient per call). Summarization can replace older messages in state (persistent).
- **Tools**: Filtered by `_tools_for_context(runtime)`: when no `customer_id`, only `create_customer`, `get_customer_products`, and `generate_image`; when `customer_id` is set, all onboarding tools except `create_customer`. If `enabled_tools` is set in context, only those tool names are bound.
- **Model**: Single model from `ctx.model` (runtime context).

## Tool context

- **Reads**: Tools receive `ToolRuntime[Context]` and read `runtime.context`: `api_base_url`, `api_key`, `user_id`, `customer_id`, `app_origin`, and optionally `accept_language` for API headers. No tool reads state or store directly.
- **Writes**: Tools return strings; the graph appends tool results as messages. Tools do not write to state or store (optional store writes at milestones can be added later).

## Life-cycle context

- **Summarization**: When `summarization_trigger_messages` or `summarization_trigger_tokens` is set and the trigger is met, the `summarize_if_needed` node runs before `call_model`, summarizes older messages, and replaces them in state (persistent). Configure `summarization_keep_messages` and `summarization_model` in context.
- **Human-in-the-loop (HITL)**: HITL is off by default (`hitl_tools` is None or {}). When you set `context.hitl_tools` to a non-empty dict, the `hitl_gate` node runs after the model and before tool execution; tool calls that require approval trigger an interrupt, and the client resumes with decisions (approve / edit / reject). Use a checkpointer when HITL is enabled. See README for the HITL client contract.

## Configuration

- **Environment**: Many context fields are overridden by env vars when not passed explicitly (e.g. `API_BASE_URL`, `API_KEY`, `USER_ID`, `CUSTOMER_ID`, `APP_ORIGIN`, `MAX_MESSAGES`, `ENABLED_TOOLS`, `SUMMARIZATION_TRIGGER_MESSAGES`, `SUMMARIZATION_TRIGGER_TOKENS`, `SUMMARIZATION_KEEP_MESSAGES`, `SUMMARIZATION_MODEL`, `ACCEPT_LANGUAGE`).
- **Configurable**: When invoking the graph, pass `context=Context(...)` or put a `Context` instance under `config["configurable"]["context"]` (or `config["context"]`) so routers and nodes receive it. For HITL, pass `thread_id` in `config["configurable"]` and use a checkpointer.

## Context schema

The graph is built with `context_schema=Context` so the runtime provides a `Context` instance. See [context.py](context.py) for all fields and defaults.

## Customer stepper flow

Customer stepper flow (steps, APIs, payloads): see [BACKEND_CUSTOMER_SCHEMA](BACKEND_CUSTOMER_SCHEMA.md) and the Customer Stepper Flow Doc plan.
