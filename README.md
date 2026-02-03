# LangGraph ReAct Memory Agent

[![CI](https://github.com/langchain-ai/memory-agent/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/langchain-ai/memory-agent/actions/workflows/unit-tests.yml)
[![Open in - LangGraph Studio](https://img.shields.io/badge/Open_in-LangGraph_Studio-00324d.svg?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI4NS4zMzMiIGhlaWdodD0iODUuMzMzIiB2ZXJzaW9uPSIxLjAiIHZpZXdCb3g9IjAgMCA2NCA2NCI+PHBhdGggZD0iTTEzIDcuOGMtNi4zIDMuMS03LjEgNi4zLTYuOCAyNS43LjQgMjQuNi4zIDI0LjUgMjUuOSAyNC41QzU3LjUgNTggNTggNTcuNSA1OCAzMi4zIDU4IDcuMyA1Ni43IDYgMzIgNmMtMTIuOCAwLTE2LjEuMy0xOSAxLjhtMzcuNiAxNi42YzIuOCAyLjggMy40IDQuMiAzLjQgNy42cy0uNiA0LjgtMy40IDcuNkw0Ny4yIDQzSDE2LjhsLTMuNC0zLjRjLTQuOC00LjgtNC44LTEwLjQgMC0xNS4ybDMuNC0zLjRoMzAuNHoiLz48cGF0aCBkPSJNMTguOSAyNS42Yy0xLjEgMS4zLTEgMS43LjQgMi41LjkuNiAxLjcgMS44IDEuNyAyLjcgMCAxIC43IDIuOCAxLjYgNC4xIDEuNCAxLjkgMS40IDIuNS4zIDMuMi0xIC42LS42LjkgMS40LjkgMS41IDAgMi43LS41IDIuNy0xIDAtLjYgMS4xLS44IDIuNi0uNGwyLjYuNy0xLjgtMi45Yy01LjktOS4zLTkuNC0xMi4zLTExLjUtOS44TTM5IDI2YzAgMS4xLS45IDIuNS0yIDMuMi0yLjQgMS41LTIuNiAzLjQtLjUgNC4yLjguMyAyIDEuNyAyLjUgMy4xLjYgMS41IDEuNCAyLjMgMiAyIDEuNS0uOSAxLjItMy41LS40LTMuNS0yLjEgMC0yLjgtMi44LS44LTMuMyAxLjYtLjQgMS42LS41IDAtLjYtMS4xLS4xLTEuNS0uNi0xLjItMS42LjctMS43IDMuMy0yLjEgMy41LS41LjEuNS4yIDEuNi4zIDIuMiAwIC43LjkgMS40IDEuOSAxLjYgMi4xLjQgMi4zLTIuMy4yLTMuMi0uOC0uMy0yLTEuNy0yLjUtMy4xLTEuMS0zLTMtMy4zLTMtLjUiLz48L3N2Zz4=)](https://langgraph-studio.vercel.app/templates/open?githubUrl=https://github.com/langchain-ai/memory-agent)

This repo provides a simple example of a ReAct-style agent with a tool to save memories. This is a simple way to let an agent persist important information to reuse later. In this case, we save all memories scoped to a configurable `user_id`, which lets the bot learn a user's preferences across conversational threads.

![Memory Diagram](./static/memory_graph.png)

## Getting Started

This quickstart will get your memory service deployed on [LangGraph Cloud](https://langchain-ai.github.io/langgraph/cloud/). Once created, you can interact with it from any API.

Assuming you have already [installed LangGraph Studio](https://github.com/langchain-ai/langgraph-studio?tab=readme-ov-file#download), to set up:

1. Create a `.env` file.

```bash
cp .env.example .env
```

2. Define required API keys in your `.env` file.

### Setup Model

The defaults values for `model` are shown below:

```yaml
model: anthropic/claude-3-5-sonnet-20240620
```

Follow the instructions below to get set up, or pick one of the additional options.

#### Anthropic

To use Anthropic's chat models:

1. Sign up for an [Anthropic API key](https://console.anthropic.com/) if you haven't already.
2. Once you have your API key, add it to your `.env` file:

```
ANTHROPIC_API_KEY=your-api-key
```

#### OpenAI

To use OpenAI's chat models:

1. Sign up for an [OpenAI API key](https://platform.openai.com/signup).
2. Once you have your API key, add it to your `.env` file:

```
OPENAI_API_KEY=your-api-key
```

3. Open in LangGraph studio. Navigate to the `memory_agent` graph and have a conversation with it! Try sending some messages saying your name and other things the bot should remember.

Assuming the bot saved some memories, create a _new_ thread using the `+` icon. Then chat with the bot again - if you've completed your setup correctly, the bot should now have access to the memories you've saved!

You can review the saved memories by clicking the "memory" button.

![Memories Explorer](./static/memories.png)

## How it works

This chat bot reads from your memory graph's `Store` to easily list extracted memories. If it calls a tool, LangGraph will route to the `store_memory` node to save the information to the store.

## Memory (onboarding agent)

The **onboarding agent** graph uses LangGraph memory so conversations can span multiple turns and, optionally, reuse data across sessions.

- **LangGraph API / `langgraph dev`:** When you run via LangGraph API or `langgraph dev`, persistence is provided automatically by the platform. The graph must not be compiled with a custom checkpointer in its definition; the platform attaches one for you.
- **Short-term memory (checkpointer):** When running standalone or in tests, compile the graph with a checkpointer (e.g. `InMemorySaver()`) so conversation state is persisted per thread. Callers must pass a config that includes `thread_id` under `configurable`, for example: `{"configurable": {"thread_id": "your-thread-id"}}`. Without this, each invoke is effectively a new conversation.
- **Production:** For production or multi-instance deployments (outside LangGraph API), compile the graph with a DB-backed checkpointer (e.g. `PostgresSaver`, `RedisSaver`, or MongoDB via `mongodb_checkpointer`) instead of `InMemorySaver`. Run `checkpointer.setup()` (or the equivalent for your backend) the first time you use it where applicable.
- **MongoDB checkpointer (standalone/production):** The project includes `langgraph-checkpoint-mongodb` and a helper for MongoDB-backed persistence. Set `MONGODB_URI` in your environment (optional `MONGODB_DB_NAME`; if unset, the database name is taken from the URI path or defaults to `checkpoint`). Use the context manager so the graph and checkpointer stay valid for the process lifetime:

  ```python
  from onboarding_agent import mongodb_checkpointer

  with mongodb_checkpointer() as (checkpointer, graph):
      result = graph.invoke(
          {"messages": [{"role": "user", "content": "Hi"}]},
          {"configurable": {"thread_id": "your-thread-id"}},
      )
  ```

  For a long-running server, run the server inside the `with` block. The default `graph` export remains without a checkpointer for use with `langgraph dev`; use `mongodb_checkpointer()` only when running standalone or outside the LangGraph platform.
- **Long-term memory (store):** When the graph is run with a runtime that provides a store (e.g. LangGraph CLI with `langgraph.json` store config), the onboarding agent can read user-scoped data from the store. It uses the namespace `("onboarding", user_id)` and injects relevant prior onboarding context into the system prompt via semantic search over the last user message. Writing to the store (e.g. saving onboarding progress or preferences) can be added via tools or nodes that call `store.put(namespace, key, value)` with the same namespace.
- **Image generation:** The `generate_image` tool is always available regardless of whether a customer exists. Users can ask for images, illustrations, or diagrams at any time. Requires `OPENAI_API_KEY` in the environment.

See [Add memory](https://docs.langchain.com/langgraph/add-memory) (short-term and long-term memory, manage checkpoints) for details. For nested or multi-agent graphs, see [Subgraphs](https://docs.langchain.com/langgraph/use-subgraphs).

### Durable execution and thread ID

For durable execution (pause/resume and recovery from failures), callers must pass a **config** that includes a **thread identifier** under `configurable`, for example: `{"configurable": {"thread_id": "your-thread-id"}}`. This tracks execution history for that conversation. When you run via **LangGraph API** or **`langgraph dev`**, the platform provides persistence and thread handling for you; when running standalone or in tests, you must compile the graph with a checkpointer (see above) and pass this config on every `invoke` or `stream` call.

**Recursion limit:** You can cap the maximum number of graph steps per run by passing **`recursion_limit`** as a **top-level** config key (not inside `configurable`), e.g. `graph.invoke(inputs, config={"recursion_limit": 50, "configurable": {"thread_id": "1"}})`. LangGraph uses a default of 1000 steps in recent versions; exceeding the limit raises `GraphRecursionError`.

### Durability mode and resuming after a failure

You can tune how often checkpoints are written by passing **`durability`** when calling `invoke` or `stream`: `"exit"` (persist only when the graph exits), `"async"` (persist asynchronously while the next step runs), or `"sync"` (persist synchronously before each step; highest durability, more overhead). Example: `graph.invoke(input, config, durability="sync")`.

To **resume after an error** (e.g. LLM outage), call `invoke` again with the **same** `thread_id` in config and **`None`** as the input. The workflow continues from the last successful checkpoint.

See [Persistence](https://docs.langchain.com/langgraph/persistence) (threads, checkpoints, get_state, update_state) and [Durable execution](https://docs.langchain.com/langgraph/durable-execution) (resume, durability modes) for details.

### Streaming and human-in-the-loop

- **Streaming:** Use `graph.stream(inputs, config, stream_mode="updates")` or `graph.astream(...)` to get state deltas after each step, or `stream_mode="messages"` for token-by-token LLM output. See [Streaming](https://docs.langchain.com/langgraph/streaming) for modes (`values`, `updates`, `messages`, `custom`, `debug`).
- **Interrupts:** For human-in-the-loop (approval, review-and-edit, tool-call approval), use `interrupt()` in a node and resume with `Command(resume=...)`; a checkpointer and `thread_id` in config are required. See [Interrupts](https://docs.langchain.com/langgraph/interrupts).

### Time-travel

When the graph is run with checkpointing (checkpointer in-process, or platform-provided when using LangGraph API), you can inspect past checkpoints, optionally modify state at a checkpoint, and resume from that point (creating a new fork).

- **In-process (standalone/tests):** Run with `invoke` or `stream` and config including `thread_id`. Use `graph.get_state_history(config)` to get past checkpoints (most recent first). Optionally call `graph.update_state(selected_state.config, values={...})` to create a new checkpoint with updated state (e.g. different or trimmed `messages`; updates go through reducers such as `add_messages`). Resume with `graph.invoke(None, new_config)` where `new_config` includes the same `thread_id` and the chosen `checkpoint_id` (from the selected state or from `update_state`’s return value). Steps before that checkpoint are replayed; steps after are re-executed.
- **Server API:** When using the LangGraph SDK against a deployed agent, use `client.threads.get_history(thread_id)`, `client.threads.update_state(thread_id, values, checkpoint_id=...)`, and `client.runs.wait(thread_id, assistant_id, input=None, checkpoint_id=...)`. See [Time travel using the server API](https://docs.langchain.com/langsmith/human-in-the-loop-time-travel) and [Use time-travel (LangGraph)](https://docs.langchain.com/oss/python/langgraph/use-time-travel).

See [Use time-travel](https://docs.langchain.com/langgraph/use-time-travel) for the full workflow (run graph, identify checkpoint, optionally update state, resume).

## How to evaluate

Memory management can be challenging to get right, especially if you add additional tools for the bot to choose between.
To tune the frequency and quality of memories your bot is saving, we recommend starting from an evaluation set, adding to it over time as you find and address common errors in your service.

We have provided a few example evaluation cases in [the test file here](./tests/integration_tests/test_graph.py). As you can see, the metrics themselves don't have to be terribly complicated, especially not at the outset.

We use [LangSmith's @unit decorator](https://docs.smith.langchain.com/how_to_guides/evaluation/unit_testing#write-a-test) to sync all the evaluations to LangSmith so you can better optimize your system and identify the root cause of any issues that may arise.

## How to customize

1. Customize memory content: we've defined a simple memory structure `content: str, context: str` for each memory, but you could structure them in other ways.
2. Provide additional tools: the bot will be more useful if you connect it to other functions.
3. Select a different model: We default to anthropic/claude-3-5-sonnet-20240620. You can select a compatible chat model using provider/model-name via configuration. Example: openai/gpt-4.
4. Customize the prompts: We provide a default prompt in the [prompts.py](src/memory_agent/prompts.py) file. You can easily update this via configuration.
