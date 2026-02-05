"""Unit tests for onboarding HITL module."""

import pytest

from onboarding_agent import hitl


def test_get_tool_calls_requiring_approval_default_policy() -> None:
    """With default policy, send_to_underwriting requires approval; create_customer does not."""
    tool_calls = [
        {"id": "1", "name": "get_customer", "args": {}},
        {"id": "2", "name": "create_customer", "args": {"full_name": "A", "email_id": "a@b.com"}},
        {"id": "3", "name": "send_to_underwriting", "args": {}},
    ]
    requiring = hitl.get_tool_calls_requiring_approval(tool_calls, None)
    assert len(requiring) == 1
    assert requiring[0]["name"] == "send_to_underwriting"


def test_get_tool_calls_requiring_approval_empty_policy_disables() -> None:
    """When policy is {}, no tool requires approval."""
    tool_calls = [
        {"id": "1", "name": "create_customer", "args": {}},
    ]
    requiring = hitl.get_tool_calls_requiring_approval(tool_calls, {})
    assert len(requiring) == 0


def test_build_hitl_interrupt_payload() -> None:
    """Interrupt payload has action_requests and review_configs in same order."""
    tool_calls = [
        {"id": "tc-1", "name": "send_to_underwriting", "args": {}},
    ]
    payload = hitl.build_hitl_interrupt_payload(tool_calls, None)
    assert "action_requests" in payload
    assert "review_configs" in payload
    assert len(payload["action_requests"]) == 1
    assert payload["action_requests"][0]["name"] == "send_to_underwriting"
    assert payload["action_requests"][0]["arguments"] == {}
    assert len(payload["review_configs"]) == 1
    assert payload["review_configs"][0]["action_name"] == "send_to_underwriting"
    assert "approve" in payload["review_configs"][0]["allowed_decisions"]


def test_process_hitl_resume_approve() -> None:
    """Process resume with approve produces one to_execute and no reject messages."""
    tool_calls = [
        {"id": "tc-1", "name": "send_to_underwriting", "args": {}},
    ]
    decisions = [{"type": "approve"}]
    reject_messages, to_execute = hitl.process_hitl_resume(tool_calls, decisions, None)
    assert len(reject_messages) == 0
    assert len(to_execute) == 1
    assert to_execute[0]["name"] == "send_to_underwriting"
    assert to_execute[0]["args"] == {}


def test_process_hitl_resume_reject() -> None:
    """Process resume with reject produces one reject ToolMessage and no to_execute."""
    tool_calls = [
        {"id": "tc-1", "name": "send_to_underwriting", "args": {}},
    ]
    decisions = [{"type": "reject", "message": "Do not send yet."}]
    reject_messages, to_execute = hitl.process_hitl_resume(tool_calls, decisions, None)
    assert len(to_execute) == 0
    assert len(reject_messages) == 1
    assert reject_messages[0].tool_call_id == "tc-1"
    assert "rejected" in reject_messages[0].content.lower()
    assert "Do not send yet" in reject_messages[0].content


def test_process_hitl_resume_edit() -> None:
    """Process resume with edit uses edited_action name and args."""
    tool_calls = [
        {"id": "tc-1", "name": "send_to_underwriting", "args": {}},
    ]
    decisions = [
        {"type": "edit", "edited_action": {"name": "send_to_underwriting", "args": {"note": "edited"}}},
    ]
    reject_messages, to_execute = hitl.process_hitl_resume(tool_calls, decisions, None)
    assert len(reject_messages) == 0
    assert len(to_execute) == 1
    assert to_execute[0]["name"] == "send_to_underwriting"
    assert to_execute[0]["args"]["note"] == "edited"


def test_process_hitl_resume_wrong_count_raises() -> None:
    """Process resume with wrong number of decisions raises ValueError."""
    tool_calls = [
        {"id": "1", "name": "send_to_underwriting", "args": {}},
        {"id": "2", "name": "send_preview_email", "args": {}},
    ]
    decisions = [{"type": "approve"}]
    with pytest.raises(ValueError, match="Decisions count"):
        hitl.process_hitl_resume(tool_calls, decisions, None)
