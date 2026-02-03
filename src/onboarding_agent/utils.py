"""Utility functions used in our graph."""

import re
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def find_cutoff_index(messages: list, keep: int) -> int:
    """Index at which to split: messages[:cutoff] summarized, messages[cutoff:] kept."""
    if len(messages) <= keep:
        return 0
    return len(messages) - keep


def format_messages_for_summary(messages: list) -> str:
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


def filename_from_mime(mime_type: str) -> str:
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


def parse_image_from_message_content(content: Any) -> tuple[str, str] | None:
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
                        return base64_str, filename_from_mime(mime_type)
        # Standard image block: base64 + mime_type, or url (data URL)
        if part_type == "image":
            base64_str = part.get("base64")
            mime_type = part.get("mime_type") or "image/jpeg"
            if base64_str:
                return str(base64_str).strip(), filename_from_mime(mime_type)
            url = part.get("url") or ""
            if url.startswith("data:image/") and ";base64," in url:
                match = re.match(r"data:image/([^;]+);base64,(.+)", url, re.DOTALL)
                if match:
                    mime_part = match.group(1).strip().lower()
                    mime_type = f"image/{mime_part}" if not mime_part.startswith("image/") else mime_part
                    base64_str = match.group(2).strip()
                    if base64_str:
                        return base64_str, filename_from_mime(mime_type)
    return None


def text_from_content_parts(content: Any) -> str:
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


def load_chat_model(fully_specified_name: str) -> BaseChatModel:
    """Load a chat model from a fully specified name.

    Args:
        fully_specified_name (str): String in the format 'provider/model'.
    """
    provider, model = fully_specified_name.split("/", maxsplit=1)
    return init_chat_model(model, model_provider=provider)
