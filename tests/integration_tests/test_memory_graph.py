"""Integration tests for the memory agent graph with checkpointer and thread_id."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from memory_agent.context import Context
from memory_agent.graph import builder

pytestmark = pytest.mark.anyio

CONFIG = {"configurable": {"thread_id": "memory-thread"}}


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_memory_graph_invokes_without_error() -> None:
    """Invoke the memory graph with a simple message; assert it completes."""
    mem_store = InMemoryStore()
    graph_with_checkpointer = builder.compile(
        store=mem_store,
        checkpointer=InMemorySaver(),
    )
    context = Context(user_id="test-user")
    result = await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "Hi, my name is Sam. Remember that.")]},
        CONFIG,
        context=context,
    )
    assert "messages" in result
    assert len(result["messages"]) > 0


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_memory_graph_multi_turn_remembers_context() -> None:
    """Send two messages in the same thread; second response should reflect the first (short-term memory)."""
    mem_store = InMemoryStore()
    graph_with_checkpointer = builder.compile(
        store=mem_store,
        checkpointer=InMemorySaver(),
    )
    context = Context(user_id="test-user")
    # First message: introduce name
    await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "Hi! I'm Alex, I like hiking. Remember this.")]},
        CONFIG,
        context=context,
    )
    # Second message: ask about the name (relies on thread checkpoint)
    result = await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "What's my name?")]},
        CONFIG,
        context=context,
    )
    assert "messages" in result
    assert len(result["messages"]) > 0
    last_msg = result["messages"][-1]
    text = getattr(last_msg, "content", str(last_msg))
    assert "alex" in text.lower(), f"Expected response to recall name 'Alex', got: {text!r}"
