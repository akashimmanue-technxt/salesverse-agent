"""MongoDB checkpointer helper for standalone or production use.

When running outside LangGraph API / langgraph dev, use the context manager
here so the onboarding graph persists conversation state to MongoDB.

See LangGraph [Persistence](https://docs.langchain.com/langgraph/persistence) (threads, checkpoints)
and [Durable execution](https://docs.langchain.com/langgraph/durable-execution) (resume, durability modes)
for details.

Durable execution:
- Use a checkpointer (this context manager or another, e.g. InMemorySaver) for durable execution.
- Pass a thread_id in config for each invoke/stream so progress is tracked per conversation
  (e.g. {"configurable": {"thread_id": "1"}}).
- To resume after an interrupt or failure, call graph.ainvoke(None, config) with the same config
  (same thread_id).
- Optionally pass durability="sync" or "async" to invoke/stream if supported by your LangGraph
  version for stronger guarantees.
- On resume, execution restarts from the last checkpoint (e.g. the start of the node that was
  running). The execute_tools node may run again and re-invoke tools. Prefer idempotent backend
  APIs (e.g. PUT by id, upsert) so replay is safe.
"""

import os
from contextlib import contextmanager
from typing import Any, Generator
from urllib.parse import urlparse

from langgraph.checkpoint.mongodb import MongoDBSaver

from onboarding_agent.graph import builder

DEFAULT_DB_NAME = "salesverse-dev-checkpoint"


def _get_db_name_from_uri(uri: str) -> str:
    """Parse database name from MongoDB URI path, or return default."""
    parsed = urlparse(uri)
    path = (parsed.path or "").strip("/")
    return path or DEFAULT_DB_NAME


def get_mongodb_config() -> tuple[str, str] | None:
    """Return (MONGODB_URI, db_name) from environment, or None if MONGODB_URI not set."""
    uri = os.environ.get("MONGODB_URI", "").strip()
    if not uri:
        return None
    db_name = os.environ.get("MONGODB_DB_NAME", "").strip() or _get_db_name_from_uri(uri)
    return (uri, db_name)


@contextmanager
def mongodb_checkpointer() -> Generator[tuple[MongoDBSaver, Any], None, None]:
    """Context manager that yields (checkpointer, graph) for use with MongoDB persistence.

    Requires MONGODB_URI in the environment. Optional MONGODB_DB_NAME
    (default: from URI path or 'checkpoint').

    Use the returned graph only while inside this context. For a long-running
    server, run the server inside the with block. Pass thread_id in config for
    each invoke/stream; to resume after failure, call graph.ainvoke(None, config)
    with the same thread_id.

    Example:
        with mongodb_checkpointer() as (checkpointer, graph):
            config = {"configurable": {"thread_id": "1"}}
            result = graph.invoke(
                {"messages": [{"role": "user", "content": "Hi"}]},
                config,
            )
            # Resume after interrupt/failure:
            result = graph.ainvoke(None, config)
    """
    config = get_mongodb_config()
    if not config:
        raise ValueError("MONGODB_URI must be set to use MongoDB checkpointer")
    uri, db_name = config
    with MongoDBSaver.from_conn_string(uri, db_name) as checkpointer:
        compiled = builder.compile(checkpointer=checkpointer)
        compiled.name = "OnboardingAgent"
        yield (checkpointer, compiled)


__all__ = ["get_mongodb_config", "mongodb_checkpointer"]
