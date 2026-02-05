"""Define the shared values."""

from __future__ import annotations

from langgraph.graph import MessagesState


class State(MessagesState):
    """Main graph state (messages only). Subclasses MessagesState for add_messages reducer."""

    last_user_image_path: str | None = None
    """Path to the user's attached image written to temp_uploads; used to inject into system prompt for this turn."""

    last_user_image_mime: str | None = None
    """MIME type of the attached image (e.g. image/webp); used to fix the message's declared type so the API accepts it."""

    hitl_gate_next: str | None = None
    """Set by hitl_gate when resuming after interrupt; routes to 'call_model' instead of 'execute_tools'. Cleared in call_model."""


__all__ = [
    "State",
]
