"""Define the runtime context information for the onboarding agent."""

import os
from dataclasses import dataclass, field, fields

from typing_extensions import Annotated

from onboarding_agent import prompts


@dataclass(kw_only=True)
class Context:
    """Main context class for the onboarding graph system."""

    user_id: str = "default"
    """The ID of the user in the conversation."""

    model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="anthropic/claude-haiku-4-5-20251001",
        metadata={
            "description": "The name of the language model to use for the agent. "
            "Should be in the form: provider/model-name. Default is Claude Haiku 4.5 (multimodal, tool use); set ANTHROPIC_API_KEY in env."
        },
    )

    system_prompt: str = prompts.SYSTEM_PROMPT

    api_base_url: str = "https://salesverse-dev-api.inxtuniverse.com/api"
    """Base URL for the backend API (e.g. https://api.example.com). Set via API_BASE_URL env."""

    api_key: str = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpZCI6IjY4NTQxMzAzNjc0ZDRhYzEwNGM0OTA1MiIsImVtYWlsIjoic2Fpa3Jpc2huYS5wQGlvcnRhdGVjaG54dC5jb20iLCJyb2xlIjoidXNlciIsImNoYW5uZWxJZCI6IjY4NTNmZDE1Njc0ZDRhYzEwNGM0OGMzOCIsInJvbGVJZCI6IjY4NTQwYjFkZDRlOTZlODQ1ZWQzZTgyNCIsInJvbGVOYW1lIjoiQk0iLCJwcm9qZWN0SWQiOiI2ODUzZmNhYTY3NGQ0YWMxMDRjNDhjMjkiLCJpYXQiOjE3Njk1MTU2NjIsImV4cCI6MTc2OTUxOTI2Mn0.ivmfYt8PA4hi7iv4hQDH0CxBis5DKqNUvKPcQblHwMQ"
    """Optional API key for auth. Set via API_KEY env."""

    customer_id: str = ""
    """Already-created customer ID; set via CUSTOMER_ID env. Used by get_customer (config only)."""

    app_origin: str = "https://salesverse-dev.inxtuniverse.com"
    """Frontend origin for preview/payment links (e.g. https://salesverse-dev.inxtuniverse.com). Set via APP_ORIGIN env."""

    max_messages: int | None = None
    """If set, only the last N messages are sent to the model (avoids context overflow). Set via MAX_MESSAGES env (integer)."""

    enabled_tools: list[str] | None = None
    """If set, only these tool names are bound to the model (e.g. ['get_customer', 'get_customer_products']). Set via ENABLED_TOOLS env (comma-separated)."""

    summarization_trigger_messages: int | None = None
    """When set, summarize conversation when len(messages) > this. Set via SUMMARIZATION_TRIGGER_MESSAGES env."""

    summarization_trigger_tokens: int | None = None
    """When set, summarize when approximate token count exceeds this. Set via SUMMARIZATION_TRIGGER_TOKENS env."""

    summarization_keep_messages: int = 20
    """Number of recent messages to keep after summarization. Set via SUMMARIZATION_KEEP_MESSAGES env."""

    summarization_model: str | None = "anthropic/claude-haiku-4-5-20251001"
    """Model for the summarizer LLM call; if None, use the main model. Set via SUMMARIZATION_MODEL env."""

    accept_language: str = ""
    """Optional Accept-Language header for API requests (e.g. en, ms). Set via ACCEPT_LANGUAGE env."""

    hitl_tools: dict[str, bool | dict] | None = None
    """Optional HITL policy: map tool name to True (all decisions) or dict with allowed_decisions, description.
    When None or {}, HITL is disabled (no tools require approval; flow is non-blocking). Set to a non-empty dict to enable HITL for specific tools (see hitl.py)."""

    def __post_init__(self):
        """Fetch env vars for attributes that were not passed as args."""
        for f in fields(self):
            if not f.init:
                continue

            if getattr(self, f.name) != f.default:
                continue

            if f.name == "max_messages":
                env_val = os.environ.get("MAX_MESSAGES")
                if env_val is not None:
                    try:
                        setattr(self, "max_messages", int(env_val))
                    except ValueError:
                        pass
                continue

            if f.name == "enabled_tools":
                env_val = os.environ.get("ENABLED_TOOLS")
                if env_val:
                    setattr(
                        self,
                        "enabled_tools",
                        [s.strip() for s in env_val.split(",") if s.strip()],
                    )
                continue

            if f.name == "summarization_trigger_messages":
                env_val = os.environ.get("SUMMARIZATION_TRIGGER_MESSAGES")
                if env_val is not None:
                    try:
                        setattr(self, "summarization_trigger_messages", int(env_val))
                    except ValueError:
                        pass
                continue

            if f.name == "summarization_trigger_tokens":
                env_val = os.environ.get("SUMMARIZATION_TRIGGER_TOKENS")
                if env_val is not None:
                    try:
                        setattr(self, "summarization_trigger_tokens", int(env_val))
                    except ValueError:
                        pass
                continue

            if f.name == "summarization_keep_messages":
                env_val = os.environ.get("SUMMARIZATION_KEEP_MESSAGES")
                if env_val is not None:
                    try:
                        setattr(self, "summarization_keep_messages", int(env_val))
                    except ValueError:
                        pass
                continue

            if f.name == "summarization_model":
                env_val = os.environ.get("SUMMARIZATION_MODEL")
                if env_val is not None:
                    setattr(self, "summarization_model", env_val or None)
                continue

            if f.name == "accept_language":
                env_val = os.environ.get("ACCEPT_LANGUAGE", "")
                if env_val is not None:
                    setattr(self, "accept_language", (env_val or "").strip())
                continue

            setattr(self, f.name, os.environ.get(f.name.upper(), f.default))
