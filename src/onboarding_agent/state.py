"""Define the shared values."""

from __future__ import annotations

from langgraph.graph import MessagesState


class State(MessagesState):
    """Main graph state (messages only). Subclasses MessagesState for add_messages reducer."""


__all__ = [
    "State",
]
