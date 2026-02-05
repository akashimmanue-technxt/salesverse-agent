"""Utility functions used in our graph."""

import base64
import re
import time
from pathlib import Path
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage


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


def get_temp_uploads_dir() -> Path:
    """Return project-root temp_uploads directory; create if missing."""
    # src/onboarding_agent/utils.py -> repo root is parent.parent.parent
    root = Path(__file__).resolve().parent.parent.parent
    temp_dir = root / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir


def _extension_from_image_bytes(data: bytes) -> str:
    """Return file extension from image magic bytes. Default .jpg."""
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if len(data) >= 6 and data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    return ".jpg"


def mime_from_extension(ext: str) -> str:
    """Map file extension to MIME type. Default image/jpeg."""
    if not ext:
        return "image/jpeg"
    e = ext.strip().lower()
    if not e.startswith("."):
        e = "." + e
    if e in (".png",):
        return "image/png"
    if e in (".webp",):
        return "image/webp"
    if e in (".gif",):
        return "image/gif"
    return "image/jpeg"


def _sanitize_base64(s: str) -> str:
    """Clean base64 string for decoding (whitespace, padding)."""
    if ";base64," in s:
        s = s.split(";base64,", 1)[1]
    s = "".join(s.split())
    s = "".join(c for c in s if c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
    r = len(s) % 4
    if r == 2:
        s += "=="
    elif r == 3:
        s += "="
    return s


def write_image_from_message(last_message: Any) -> tuple[str | None, str | None]:
    """If last_message (e.g. HumanMessage) contains an image, write it to temp_uploads and return (path, mime). Otherwise return (None, None)."""
    parsed = parse_image_from_message_content(last_message)
    if not parsed:
        return None, None
    base64_str, filename = parsed
    try:
        content_bytes = base64.b64decode(_sanitize_base64(base64_str), validate=True)
    except Exception:
        return None, None
    ext = _extension_from_image_bytes(content_bytes)
    mime = mime_from_extension(ext)
    unique_name = f"upload_{int(time.time() * 1000)}{ext}"
    temp_dir = get_temp_uploads_dir()
    out_path = temp_dir / unique_name
    out_path.write_bytes(content_bytes)
    return str(out_path.resolve()), mime


def parse_image_from_message_content(content: Any) -> tuple[str, str] | None:
    """Parse the first image from message content (list of parts) or from a message-like object. Return (base64_str, filename) or None.

    Accepts either a list of content blocks or a message-like object (uses content_blocks then content).
    Supports:
    - OpenAI-style: {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}
    - Standard: {"type": "image", "base64": "...", "mime_type": "image/jpeg"}
    - Standard: {"type": "image", "url": "data:image/...;base64,..."}
    """
    if isinstance(content, list):
        parts = content
    else:
        parts = getattr(content, "content_blocks", None) if content is not None else None
        if parts is None and content is not None:
            parts = getattr(content, "content", None)
        if not isinstance(parts, list):
            return None
    for part in parts:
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


def _get_content_parts(message: Any) -> list | None:
    """Get content as list of parts from a message (content_blocks or content). Return None if not a list."""
    if message is None:
        return None
    parts = getattr(message, "content_blocks", None)
    if parts is None:
        parts = getattr(message, "content", None)
    return parts if isinstance(parts, list) else None


def _message_has_image_block(parts: list) -> bool:
    """Return True if any part is an image (image_url or image type)."""
    for part in parts:
        if not isinstance(part, dict):
            continue
        t = part.get("type")
        if t == "image_url":
            return True
        if t == "image":
            return True
    return False


def message_has_image(message: Any) -> bool:
    """Return True if the message has an image block (image_url or image)."""
    parts = _get_content_parts(message)
    return bool(parts and _message_has_image_block(parts))


def _data_url_with_mime(url: str, correct_mime: str) -> str:
    """Replace the MIME type in a data URL (data:image/xxx;base64,payload) with correct_mime."""
    if ";base64," not in url or not url.strip().lower().startswith("data:image/"):
        return url
    parts = url.split(";base64,", 1)
    payload = parts[1] if len(parts) == 2 else ""
    return f"data:{correct_mime};base64,{payload}"


def fix_message_image_mime(message: Any, correct_mime: str) -> Any:
    """Set the image part's declared MIME type to correct_mime so the API accepts the message.

    Returns a new HumanMessage with the same content but image_url/image block MIME updated.
    If the message has no image block, returns the message unchanged.
    """
    parts = _get_content_parts(message)
    if not parts or not _message_has_image_block(parts):
        return message
    new_parts = []
    for part in parts:
        if not isinstance(part, dict):
            new_parts.append(part)
            continue
        part = dict(part)
        if part.get("type") == "image_url":
            image_url = part.get("image_url")
            if isinstance(image_url, dict):
                url = image_url.get("url") or ""
                if url:
                    part["image_url"] = {**image_url, "url": _data_url_with_mime(url, correct_mime)}
            elif image_url:
                part["image_url"] = _data_url_with_mime(str(image_url), correct_mime)
        elif part.get("type") == "image":
            part["mime_type"] = correct_mime
            if part.get("media_type") is not None:
                part["media_type"] = correct_mime
            url = part.get("url")
            if url and isinstance(url, str):
                part["url"] = _data_url_with_mime(url, correct_mime)
        new_parts.append(part)
    return HumanMessage(content=new_parts)


def replace_message_image_with_text_note(message: Any, attachment_note: str) -> Any:
    """Replace image content in a message with a text note. Used when image was extracted to a file.

    If the message has no image block, returns the message unchanged. Otherwise returns a new
    HumanMessage containing only the text parts plus the attachment_note (so the LLM is not
    sent raw image bytes and avoids provider media-type validation).
    """
    parts = _get_content_parts(message)
    if not parts:
        return message
    if not _message_has_image_block(parts):
        return message
    text_bits = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text_bits.append(part.get("text", "") or "")
    combined = "\n".join(t for t in text_bits if t).strip()
    if attachment_note:
        combined = f"{combined}\n\n{attachment_note}".strip() if combined else attachment_note
    return HumanMessage(content=combined or attachment_note)


def load_chat_model(fully_specified_name: str) -> BaseChatModel:
    """Load a chat model from a fully specified name.

    Args:
        fully_specified_name (str): String in the format 'provider/model'.
    """
    provider, model = fully_specified_name.split("/", maxsplit=1)
    return init_chat_model(model, model_provider=provider)
