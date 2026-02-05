"""Human-in-the-loop (HITL) for onboarding agent tool calls.

When enabled, tool calls that require approval pause execution via interrupt().
The client resumes with decisions (approve, edit, reject) in the same order as
the action_requests. See README for the client contract.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import ToolMessage

# Tools that require human approval before execution (sensitive actions).
# create_customer is not included; the agent may create the customer without approval.
HITL_TOOL_NAMES = frozenset({
    "send_preview_email",
    "send_to_underwriting",
    "proceed_to_payment",
    "send_payment_link_email",
    "complete_payment",
})

# Default: allow approve, edit, reject for all HITL tools.
HITL_POLICY: dict[str, dict[str, Any]] = {
    name: {"allowed_decisions": ["approve", "edit", "reject"]}
    for name in HITL_TOOL_NAMES
}


def _tool_call_repr(tc: dict[str, Any]) -> dict[str, Any]:
    """Extract name, args, id for a tool call (AIMessage.tool_calls item)."""
    return {
        "id": tc.get("id", ""),
        "name": tc.get("name", ""),
        "args": tc.get("args") or {},
    }


def _requires_approval(tool_name: str, policy: dict[str, Any] | None) -> bool:
    """Return True if this tool name requires HITL approval."""
    if policy is not None and policy == {}:
        return False
    if policy is None:
        policy = HITL_POLICY
    if tool_name in policy and policy[tool_name] is False:
        return False
    return tool_name in HITL_TOOL_NAMES or (policy and tool_name in policy)


def build_hitl_interrupt_payload(
    tool_calls: list[dict[str, Any]],
    policy: dict[str, Any] | None = None,
    description_prefix: str = "Tool execution pending approval",
) -> dict[str, Any]:
    """Build a JSON-serializable payload for interrupt() from tool_calls.

    Filters to only tool calls that require approval under the policy.
    Returns a dict with action_requests and review_configs for the client.
    """
    if policy is None:
        policy = HITL_POLICY
    action_requests = []
    review_configs = []
    for tc in tool_calls:
        name = (tc.get("name") or "").strip()
        if not name or not _requires_approval(name, policy):
            continue
        args = tc.get("args") or {}
        cfg = policy.get(name)
        if isinstance(cfg, dict):
            allowed = cfg.get("allowed_decisions", ["approve", "edit", "reject"])
            desc = cfg.get("description", "")
        else:
            allowed = ["approve", "edit", "reject"]
            desc = ""
        description = desc or f"{description_prefix}: {name} with args {json.dumps(args, default=str)[:200]}"
        action_requests.append({
            "id": tc.get("id", ""),
            "name": name,
            "arguments": args,
            "description": description,
        })
        review_configs.append({
            "action_name": name,
            "allowed_decisions": allowed,
        })
    return {
        "action_requests": action_requests,
        "review_configs": review_configs,
    }


def process_hitl_resume(
    tool_calls: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    policy: dict[str, Any] | None = None,
) -> tuple[list[ToolMessage], list[dict[str, Any]]]:
    """Process resume decisions and return reject ToolMessages and tool calls to execute.

    decisions must be in the same order as the action_requests that were interrupted
    (i.e. the same order as the tool_calls that required approval).

    Returns:
        (reject_messages, to_execute)
        - reject_messages: list of ToolMessage for rejected actions (content = feedback).
        - to_execute: list of {"id": tool_call_id, "name": name, "args": args} for
          approved or edited actions to run.
    """
    if policy is None:
        policy = HITL_POLICY
    # Build list of (tool_call, index) for those that required approval
    requiring_approval = []
    for i, tc in enumerate(tool_calls):
        name = (tc.get("name") or "").strip()
        if _requires_approval(name, policy):
            requiring_approval.append((tc, len(requiring_approval)))
    if len(decisions) != len(requiring_approval):
        raise ValueError(
            f"Decisions count ({len(decisions)}) does not match "
            f"action_requests count ({len(requiring_approval)})"
        )
    # Normalize: allow client to send ["approve"] or [{"type": "approve"}]
    normalized = []
    for d in decisions:
        if isinstance(d, str):
            normalized.append({"type": d})
        elif isinstance(d, dict):
            normalized.append(d)
        else:
            normalized.append({"type": "reject"})
    decisions = normalized
    reject_messages = []
    to_execute = []
    for (tc, _), decision in zip(requiring_approval, decisions):
        decision_type = (decision.get("type") or "reject").lower()
        tool_call_id = tc.get("id", "")
        name = (tc.get("name") or "").strip()
        args = dict(tc.get("args") or {})
        if decision_type == "approve":
            to_execute.append({"id": tool_call_id, "name": name, "args": args})
        elif decision_type == "edit":
            edited = decision.get("edited_action") or {}
            to_execute.append({
                "id": tool_call_id,
                "name": edited.get("name", name),
                "args": edited.get("args", args),
            })
        else:
            msg = (decision.get("message") or "Action rejected.").strip()
            reject_messages.append(
                ToolMessage(
                    content=f"Human rejected this action. {msg}",
                    tool_call_id=tool_call_id,
                )
            )
    return (reject_messages, to_execute)


def get_tool_calls_requiring_approval(
    tool_calls: list[dict[str, Any]],
    policy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return the subset of tool_calls that require approval under the policy."""
    if policy is None:
        policy = HITL_POLICY
    return [
        tc for tc in tool_calls
        if _requires_approval((tc.get("name") or "").strip(), policy)
    ]


__all__ = [
    "HITL_POLICY",
    "HITL_TOOL_NAMES",
    "build_hitl_interrupt_payload",
    "process_hitl_resume",
    "get_tool_calls_requiring_approval",
]
