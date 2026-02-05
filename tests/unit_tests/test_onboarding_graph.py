"""Unit tests for onboarding graph helpers (_build_user_info, _build_conversation_context, _tools_for_context, summarize_if_needed)."""

import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from onboarding_agent.context import Context
from onboarding_agent.graph import (
    ONBOARDING_TOOLS,
    _build_conversation_context,
    _build_user_info,
    _get_context_from_config,
    _is_first_turn,
    _should_summarize,
    _tools_for_context,
    call_model,
    extract_user_image,
    route_after_start,
    summarize_if_needed,
)
from onboarding_agent import prompts, tools
from onboarding_agent.state import State
from onboarding_agent import utils

pytestmark = pytest.mark.anyio


class _MockRuntime:
    """Minimal runtime stand-in with .context for testing graph helpers."""

    def __init__(self, context: Context) -> None:
        self.context = context


def test_build_user_info_with_customer_id() -> None:
    """With customer_id set (config), prompt includes customer ID and Steps 1-6 flow reminder."""
    ctx = Context(user_id="u1", customer_id="cust-123")
    runtime = _MockRuntime(ctx)
    text = _build_user_info(runtime)
    assert "Current user ID: u1" in text
    assert "Customer ID (from config): cust-123" in text
    assert "Customer already exists" in text
    assert "get_customer" in text
    assert "update_customer" in text
    assert "Steps 1-6" in text or "Steps 1" in text
    assert "Before suggesting products" in text
    assert "passport/IC upload" in text
    assert "occupation" in text


def test_build_user_info_without_customer_id() -> None:
    """Without customer_id, prompt instructs to create a customer first and not to upload file until then."""
    ctx = Context(user_id="u1", customer_id="")
    runtime = _MockRuntime(ctx)
    text = _build_user_info(runtime)
    assert "Current user ID: u1" in text
    assert "No customer is linked yet" in text
    assert "create a customer first" in text
    assert "create_customer" in text
    assert "Do not call get_customer" in text and "until" in text
    assert "upload_kyc_document" in text
    assert "Do not attempt file upload" in text


def test_build_conversation_context_empty_when_no_messages() -> None:
    """When state has no messages, conversation_context is empty."""
    state: State = {"messages": []}
    assert _build_conversation_context(state) == ""


def test_build_conversation_context_reminder_when_messages_exist() -> None:
    """When state has messages, conversation_context is the do-not-re-ask reminder and progress hint."""
    state: State = {"messages": [HumanMessage(content="Hi")]}
    text = _build_conversation_context(state)
    assert "Reminder" in text
    assert "already provided" in text
    assert "do not ask for them again" in text
    assert "name" in text and "email" in text and "mobile" in text
    assert "step" in text or "still needed" in text or "ask only for what" in text


def test_is_first_turn_true_when_single_human_message() -> None:
    """_is_first_turn is True when state has exactly one message and it is from the user."""
    state: State = {"messages": [HumanMessage(content="Hi")]}
    assert _is_first_turn(state) is True


def test_is_first_turn_false_when_no_messages() -> None:
    """_is_first_turn is False when state has no messages."""
    state: State = {"messages": []}
    assert _is_first_turn(state) is False


def test_is_first_turn_false_when_two_messages() -> None:
    """_is_first_turn is False when state has more than one message."""
    state: State = {
        "messages": [
            HumanMessage(content="Hi"),
            AIMessage(content="Hello! How can I help?"),
        ]
    }
    assert _is_first_turn(state) is False


def test_is_first_turn_false_when_single_ai_message() -> None:
    """_is_first_turn is False when the only message is not from the user."""
    state: State = {"messages": [AIMessage(content="Hello")]}
    assert _is_first_turn(state) is False


def test_tools_for_context_with_customer_id_returns_all_tools() -> None:
    """With customer_id set, all onboarding tools except create_customer are allowed (when enabled_tools not set)."""
    ctx = Context(user_id="u1", customer_id="cust-123")
    runtime = _MockRuntime(ctx)
    result = _tools_for_context(runtime)
    assert tools.get_customer in result
    assert tools.get_customer_products in result
    assert tools.create_customer not in result
    assert tools.update_customer in result
    assert tools.upload_kyc_document in result
    assert tools.send_preview_email in result
    assert tools.upload_signature in result
    assert tools.send_to_underwriting in result
    assert tools.proceed_to_payment in result
    assert tools.send_payment_link_email in result
    assert tools.complete_payment in result
    assert len(result) == len(ONBOARDING_TOOLS) - 1


def test_tools_for_context_without_customer_id_excludes_get_customer() -> None:
    """Without customer_id, get_customer and update_customer are not in the bound tools; generate_image is allowed."""
    ctx = Context(user_id="u1", customer_id="")
    runtime = _MockRuntime(ctx)
    result = _tools_for_context(runtime)
    assert tools.get_customer not in result
    assert tools.update_customer not in result
    assert tools.get_customer_products in result
    assert tools.create_customer in result
    assert tools.generate_image in result
    assert len(result) == 3


def test_tools_for_context_without_customer_id_and_enabled_tools() -> None:
    """When customer_id is empty, enabled_tools is intersected with allowed set (no get_customer)."""
    ctx = Context(
        user_id="u1",
        customer_id="",
        enabled_tools=["get_customer", "create_customer", "get_customer_products"],
    )
    runtime = _MockRuntime(ctx)
    result = _tools_for_context(runtime)
    assert tools.get_customer not in result
    assert tools.create_customer in result
    assert tools.get_customer_products in result
    assert len(result) == 2


def test_tools_for_context_with_customer_id_and_enabled_tools() -> None:
    """When customer_id is set, enabled_tools filters the allowed list (create_customer excluded when customer exists)."""
    ctx = Context(
        user_id="u1",
        customer_id="cust-123",
        enabled_tools=["get_customer", "create_customer"],
    )
    runtime = _MockRuntime(ctx)
    result = _tools_for_context(runtime)
    assert tools.get_customer in result
    assert tools.create_customer not in result
    assert tools.get_customer_products not in result
    assert len(result) == 1


# --- summarize_if_needed ---


def test_should_summarize_no_trigger_returns_false() -> None:
    """When no trigger is configured, _should_summarize returns False."""
    ctx = Context(user_id="u1", summarization_trigger_messages=None)
    state = State(messages=[HumanMessage(content="Hi")] * 100)
    assert _should_summarize(state, ctx) is False


def test_should_summarize_short_messages_returns_false() -> None:
    """When messages are below trigger, _should_summarize returns False."""
    ctx = Context(user_id="u1", summarization_trigger_messages=50)
    state = State(messages=[HumanMessage(content="Hi")] * 10)
    assert _should_summarize(state, ctx) is False


def test_should_summarize_above_message_trigger_returns_true() -> None:
    """When len(messages) >= trigger, _should_summarize returns True."""
    ctx = Context(user_id="u1", summarization_trigger_messages=5)
    state = State(messages=[HumanMessage(content="Hi")] * 6)
    assert _should_summarize(state, ctx) is True


# --- _get_context_from_config ---


def test_get_context_from_config_none_returns_none() -> None:
    """When config is None, _get_context_from_config returns None."""
    assert _get_context_from_config(None) is None


def test_get_context_from_config_runtime_returns_context() -> None:
    """When config has .context (Runtime), _get_context_from_config returns it."""
    ctx = Context(user_id="u1", customer_id="c1")
    runtime = _MockRuntime(ctx)
    assert _get_context_from_config(runtime) is ctx


def test_get_context_from_config_dict_with_context() -> None:
    """When config is dict with 'context' key, _get_context_from_config returns it."""
    ctx = Context(user_id="u1")
    assert _get_context_from_config({"context": ctx}) is ctx


# --- route_after_start ---


def test_route_after_start_returns_summarize_when_trigger_met() -> None:
    """When summarization trigger is met and context has trigger set, route to summarize_if_needed."""
    ctx = Context(user_id="u1", summarization_trigger_messages=5)
    state = State(messages=[HumanMessage(content="Hi")] * 6)
    assert route_after_start(state, _MockRuntime(ctx)) == "summarize_if_needed"


def test_route_after_start_returns_call_model_when_image() -> None:
    """When last message has image and no summarization trigger, route to call_model (model decides if KYC upload)."""
    ctx = Context(user_id="u1", summarization_trigger_messages=None)
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}]
    state = State(messages=[HumanMessage(content=content)])
    assert route_after_start(state, _MockRuntime(ctx)) == "call_model"


def test_route_after_start_returns_call_model_otherwise() -> None:
    """When no summarization and no image, route to call_model."""
    ctx = Context(user_id="u1", summarization_trigger_messages=None)
    state = State(messages=[HumanMessage(content="Just text")])
    assert route_after_start(state, _MockRuntime(ctx)) == "call_model"


def test_route_after_start_without_config_defaults_to_call_model_when_no_image() -> None:
    """When config is None and no image, route to call_model (safe default)."""
    state = State(messages=[HumanMessage(content="Hi")])
    assert route_after_start(state, None) == "call_model"


def test_route_after_start_summarize_takes_precedence_over_image() -> None:
    """When both summarization trigger and image are present, route to summarize_if_needed first."""
    ctx = Context(user_id="u1", summarization_trigger_messages=2)
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}]
    state = State(messages=[HumanMessage(content=content), HumanMessage(content=content)])
    assert route_after_start(state, _MockRuntime(ctx)) == "summarize_if_needed"


# --- extract_user_image ---


def test_extract_user_image_empty_messages_returns_none_path() -> None:
    """When there are no messages, extract_user_image sets last_user_image_path and last_user_image_mime to None."""
    state = State(messages=[])
    result = extract_user_image(state)
    assert result == {"last_user_image_path": None, "last_user_image_mime": None}


def test_extract_user_image_last_message_not_human_returns_none_path() -> None:
    """When the last message is not a HumanMessage, extract_user_image sets last_user_image_path and last_user_image_mime to None."""
    from langchain_core.messages import AIMessage

    state = State(messages=[HumanMessage(content="Hi"), AIMessage(content="Hello")])
    result = extract_user_image(state)
    assert result == {"last_user_image_path": None, "last_user_image_mime": None}


def test_extract_user_image_last_message_human_with_image_writes_and_returns_path() -> None:
    """When the last message is a HumanMessage with an image, extract_user_image writes the file and returns path and mime."""
    import base64

    payload = base64.b64encode(b"fake image bytes").decode("ascii")
    content = [
        {"type": "text", "text": "here is my passport"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{payload}"}},
    ]
    state = State(messages=[HumanMessage(content=content)])
    result = extract_user_image(state)
    assert "last_user_image_path" in result
    assert "last_user_image_mime" in result
    path = result["last_user_image_path"]
    assert path is not None
    assert Path(path).exists()
    assert Path(path).read_bytes() == b"fake image bytes"
    assert result["last_user_image_mime"] == "image/jpeg"  # magic bytes default to .jpg
    Path(path).unlink(missing_ok=True)


def test_extract_user_image_last_message_human_no_image_returns_none_path() -> None:
    """When the last message is a HumanMessage with no image, extract_user_image sets last_user_image_path and last_user_image_mime to None."""
    state = State(messages=[HumanMessage(content="Just text, no image")])
    result = extract_user_image(state)
    assert result == {"last_user_image_path": None, "last_user_image_mime": None}


@pytest.mark.anyio
async def test_summarize_if_needed_no_trigger_returns_empty() -> None:
    """When no trigger is set, summarize_if_needed returns no update."""
    ctx = Context(user_id="u1", summarization_trigger_messages=None)
    runtime = _MockRuntime(ctx)
    state = State(messages=[HumanMessage(content="Hi")] * 30)
    result = await summarize_if_needed(state, runtime)
    assert result == {}


@pytest.mark.anyio
async def test_summarize_if_needed_short_messages_returns_empty() -> None:
    """When messages are below trigger, summarize_if_needed returns no update."""
    ctx = Context(
        user_id="u1",
        summarization_trigger_messages=50,
        summarization_keep_messages=20,
    )
    runtime = _MockRuntime(ctx)
    state = State(messages=[HumanMessage(content="Hi")] * 10)
    result = await summarize_if_needed(state, runtime)
    assert result == {}


@pytest.mark.anyio
async def test_summarize_if_needed_long_messages_returns_update() -> None:
    """When trigger is met, summarize_if_needed returns state update that shortens messages."""
    from langchain_core.messages import RemoveMessage
    from langgraph.graph.message import REMOVE_ALL_MESSAGES

    ctx = Context(
        user_id="u1",
        summarization_trigger_messages=5,
        summarization_keep_messages=2,
    )
    runtime = _MockRuntime(ctx)
    state = State(messages=[HumanMessage(content=f"Msg {i}") for i in range(7)])

    mock_llm = AsyncMock()
    mock_response = MagicMock()
    mock_response.content = "Summary of the conversation."
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    with patch("onboarding_agent.graph.utils.load_chat_model", return_value=mock_llm):
        result = await summarize_if_needed(state, runtime)

    assert "messages" in result
    msgs = result["messages"]
    assert len(msgs) >= 2
    assert isinstance(msgs[0], RemoveMessage) and msgs[0].id == REMOVE_ALL_MESSAGES
    assert any(
        "summary" in getattr(m, "content", "").lower()
        for m in msgs
        if hasattr(m, "content")
    )
    mock_llm.ainvoke.assert_called_once()


# --- generate_image ---


def test_generate_image_in_onboarding_tools() -> None:
    """generate_image is included in ONBOARDING_TOOLS so the model can call it."""
    assert tools.generate_image in ONBOARDING_TOOLS


@pytest.mark.anyio
async def test_generate_image_returns_url_when_mocked() -> None:
    """When OpenAI Images API is mocked, generate_image returns a string with the image URL."""
    mock_response = MagicMock()
    mock_response.data = [MagicMock(url="https://example.com/generated.png")]
    mock_client = MagicMock()
    mock_client.images.generate = AsyncMock(return_value=mock_response)

    class _ToolRuntime:
        def __init__(self, context: Context) -> None:
            self.context = context

    runtime = _ToolRuntime(Context(user_id="u1"))
    with patch("onboarding_agent.tools.AsyncOpenAI", return_value=mock_client):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            result = await tools.generate_image.coroutine(
                prompt="a gray cat",
                runtime=runtime,
            )
    assert "Image generated:" in result
    assert "https://example.com/generated.png" in result


@pytest.mark.anyio
async def test_generate_image_returns_error_when_no_api_key() -> None:
    """When OPENAI_API_KEY is not set, generate_image returns an error string."""

    class _ToolRuntime:
        def __init__(self, context: Context) -> None:
            self.context = context

    runtime = _ToolRuntime(Context(user_id="u1"))
    with patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False):
        result = await tools.generate_image.coroutine(
            prompt="a cat",
            runtime=runtime,
        )
    assert "Error" in result
    assert "OPENAI_API_KEY" in result


@pytest.mark.anyio
async def test_generate_image_with_optional_params_passes_kwargs() -> None:
    """When quality and model gpt-image-1 are passed, client.images.generate receives them."""
    mock_response = MagicMock()
    mock_response.data = [MagicMock(url=None, b64_json="base64data123")]
    mock_client = MagicMock()
    mock_client.images.generate = AsyncMock(return_value=mock_response)

    class _ToolRuntime:
        def __init__(self, context: Context) -> None:
            self.context = context

    runtime = _ToolRuntime(Context(user_id="u1"))
    with patch("onboarding_agent.tools.AsyncOpenAI", return_value=mock_client):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            result = await tools.generate_image.coroutine(
                prompt="a sunset",
                runtime=runtime,
                model="gpt-image-1",
                quality="high",
                output_format="png",
            )
    assert "Image generated" in result
    assert "base64" in result
    call_kwargs = mock_client.images.generate.call_args[1]
    assert call_kwargs["model"] == "gpt-image-1"
    assert call_kwargs["quality"] == "high"
    assert call_kwargs["output_format"] == "png"


@pytest.mark.anyio
async def test_generate_image_returns_base64_message_when_b64_response() -> None:
    """When API returns base64 (no url), tool returns short message with base64 length."""
    mock_response = MagicMock()
    mock_response.data = [MagicMock(url=None, b64_json="abc123base64data")]
    mock_client = MagicMock()
    mock_client.images.generate = AsyncMock(return_value=mock_response)

    class _ToolRuntime:
        def __init__(self, context: Context) -> None:
            self.context = context

    runtime = _ToolRuntime(Context(user_id="u1"))
    with patch("onboarding_agent.tools.AsyncOpenAI", return_value=mock_client):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            result = await tools.generate_image.coroutine(
                prompt="a logo",
                runtime=runtime,
                model="gpt-image-1",
            )
    assert "Image generated" in result
    assert "base64" in result
    assert "characters" in result
    assert "16 characters" in result


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_create_customer_includes_step1_defaults(mock_client_class) -> None:
    """Test create_customer sends Step 1 default fields (status, currency, smokingStatus, health defaults) in POST body."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"id": "new-1", "fullName": "Test User"}
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    await tools.create_customer.coroutine(
        full_name="Test User",
        email_id="test@example.com",
        mobile_number="+60123456789",
        dob="1990-01-15",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="IC",
        runtime=runtime,
    )
    mock_client.post.assert_called_once()
    body = mock_client.post.call_args[1]["json"]
    assert body["status"] == "InProgress"
    assert body["currency"] == "VND"
    assert body["smokingStatus"] == "no"
    assert body["diagnosed_conditions_diabetes"] == "no"
    assert body["paymentCompleted"] is False
    assert body["paymentLinkEmailSent"] is False


async def test_create_customer_rejects_empty_full_name() -> None:
    """create_customer returns error when full_name is empty or whitespace."""
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.create_customer.coroutine(
        full_name="   ",
        email_id="a@b.com",
        mobile_number="1234567890",
        dob="1990-01-15",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="Passport",
        runtime=runtime,
    )
    assert "Error:" in result
    assert "full_name" in result
    assert "Tell the user:" in result


async def test_create_customer_rejects_empty_email_id() -> None:
    """create_customer returns error when email_id is empty."""
    runtime = _MockRuntime(
        Context(user_id="u1", api_base_url="https://api.test.com", api_key="key")
    )
    result = await tools.create_customer.coroutine(
        full_name="Jane Doe",
        email_id="",
        mobile_number="1234567890",
        dob="1990-01-15",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="IC",
        runtime=runtime,
    )
    assert "Error:" in result
    assert "email_id" in result


async def test_create_customer_rejects_empty_dob() -> None:
    """create_customer returns error when dob is empty."""
    runtime = _MockRuntime(
        Context(user_id="u1", api_base_url="https://api.test.com", api_key="key")
    )
    result = await tools.create_customer.coroutine(
        full_name="Jane Doe",
        email_id="j@b.com",
        mobile_number="1234567890",
        dob="  ",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="Passport",
        runtime=runtime,
    )
    assert "Error:" in result
    assert "dob" in result


async def test_create_customer_rejects_invalid_dob_format() -> None:
    """create_customer returns error when dob is not YYYY-MM-DD."""
    runtime = _MockRuntime(
        Context(user_id="u1", api_base_url="https://api.test.com", api_key="key")
    )
    result = await tools.create_customer.coroutine(
        full_name="Jane Doe",
        email_id="j@b.com",
        mobile_number="1234567890",
        dob="01-15-1990",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="Passport",
        runtime=runtime,
    )
    assert "Error:" in result
    assert "YYYY-MM-DD" in result


async def test_create_customer_rejects_invalid_kyc_type() -> None:
    """create_customer returns error when kyc_authentication_ckyc is not Passport or IC."""
    runtime = _MockRuntime(
        Context(user_id="u1", api_base_url="https://api.test.com", api_key="key")
    )
    result = await tools.create_customer.coroutine(
        full_name="Jane Doe",
        email_id="j@b.com",
        mobile_number="1234567890",
        dob="1990-01-15",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="DriversLicense",
        runtime=runtime,
    )
    assert "Error:" in result
    assert "Passport" in result and "IC" in result


async def test_create_customer_rejects_invalid_gender() -> None:
    """create_customer returns error when gender is not male or female."""
    runtime = _MockRuntime(
        Context(user_id="u1", api_base_url="https://api.test.com", api_key="key")
    )
    result = await tools.create_customer.coroutine(
        full_name="Jane Doe",
        email_id="j@b.com",
        mobile_number="1234567890",
        dob="1990-01-15",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="Passport",
        gender="other",
        runtime=runtime,
    )
    assert "Error:" in result
    assert "male" in result and "female" in result


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_create_customer_normalizes_kyc_and_gender(mock_client_class) -> None:
    """create_customer normalizes lowercase kyc (passport->Passport) and gender (Female->female) and sends to API."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"id": "new-1", "fullName": "Test"}
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    await tools.create_customer.coroutine(
        full_name="Test User",
        email_id="test@example.com",
        mobile_number="+60123456789",
        dob="1990-01-15",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="passport",
        gender="Female",
        runtime=runtime,
    )
    body = mock_client.post.call_args[1]["json"]
    assert body["kycAuthenticationCKYC"] == "Passport"
    assert body["gender"] == "female"


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_update_customer_mocked(mock_client_class) -> None:
    """Test update_customer sends PUT to .../customers/{id} with correct body."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"id": "cust-123", "fullName": "Rahul Sharma"}
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        occupation="Professionals",
        priority_based_on_needs="Protection",
        risk_profile="Medium",
    )
    assert "cust-123" in result or "Rahul" in result
    mock_client.put.assert_called_once()
    call_args = mock_client.put.call_args
    assert "/customers/cust-123" in call_args[0][0]
    assert call_args[1]["json"]["occupation"] == "Professionals"
    assert call_args[1]["json"]["priorityBasedOnNeeds"] == "Protection"
    assert call_args[1]["json"]["riskProfile"] == "Medium"


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_update_customer_residential_address_and_payment_frequency_mocked(
    mock_client_class,
) -> None:
    """Test update_customer sends residentialAddress and paymentFrequency in PUT body."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "id": "cust-123",
        "residentialAddress": {"state": "Camiguin", "city": "6847d23abd36a4587a91ae44", "telephone": "01231823123"},
        "paymentFrequency": "Annual",
    }
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        residential_address_state="Camiguin",
        residential_address_city="6847d23abd36a4587a91ae44",
        residential_address_telephone="01231823123",
        payment_frequency="Annual",
    )
    assert "cust-123" in result or "Annual" in result
    mock_client.put.assert_called_once()
    call_args = mock_client.put.call_args
    json_body = call_args[1]["json"]
    assert json_body["residentialAddress"]["state"] == "Camiguin"
    assert json_body["residentialAddress"]["city"] == "6847d23abd36a4587a91ae44"
    assert json_body["residentialAddress"]["telephone"] == "01231823123"
    assert json_body["paymentFrequency"] == "Annual"


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_update_customer_product_with_plan_mocked(mock_client_class) -> None:
    """Test update_customer sends productWithPlan in PUT body when product_with_plan JSON is provided."""
    product_json = '{"productName":"M-Health (Male)","gender":"male","eligibility":"Age 1 month - 60 years","coverage":[],"coverageLimits":{},"sumInsured":"RM 20,000 – RM 250,000","riders":[],"plans":[]}'
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"id": "cust-123", "productWithPlan": {"productName": "M-Health (Male)"}}
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        product_with_plan=product_json,
    )
    assert "cust-123" in result or "M-Health" in result
    mock_client.put.assert_called_once()
    call_args = mock_client.put.call_args
    json_body = call_args[1]["json"]
    assert "productWithPlan" in json_body
    assert json_body["productWithPlan"]["productName"] == "M-Health (Male)"
    assert json_body["productWithPlan"]["gender"] == "male"
    assert json_body["productWithPlan"]["eligibility"] == "Age 1 month - 60 years"
    assert json_body["productWithPlan"]["sumInsured"] == "RM 20,000 – RM 250,000"
    assert json_body["productWithPlan"]["coverage"] == []
    assert json_body["productWithPlan"]["riders"] == []
    assert json_body["productWithPlan"]["plans"] == []


async def test_update_customer_rejects_invalid_premium_frequency() -> None:
    """update_customer returns error when premium_frequency is not Monthly/Quarterly/HalfYearly/Annual."""
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        premium_frequency="Weekly",
    )
    assert "Error:" in result
    assert "Monthly" in result and "Annual" in result


async def test_update_customer_rejects_invalid_status() -> None:
    """update_customer returns error when status is not a valid CustomerStatus."""
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        status="InvalidStatus",
    )
    assert "Error:" in result
    assert "status" in result.lower()


async def test_update_customer_rejects_invalid_nominee_gender() -> None:
    """update_customer returns error when a nominee has gender not male or female."""
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        nominees='[{"name":"N1","dob":"2000-01-01","gender":"other","relationship":"Spouse","percentage":100}]',
    )
    assert "Error:" in result
    assert "nominee" in result.lower() and ("male" in result or "female" in result)


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_update_customer_normalizes_premium_frequency(mock_client_class) -> None:
    """update_customer normalizes premium_frequency (e.g. annual -> Annual) and sends to API."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"id": "cust-123"}
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    await tools.update_customer.coroutine(
        runtime=runtime,
        premium_frequency="quarterly",
    )
    assert mock_client.put.call_args[1]["json"]["premiumFrequency"] == "Quarterly"


@patch("onboarding_agent.tools._fetch_customer")
async def test_send_to_underwriting_underwriting_failed_status(mock_fetch) -> None:
    """send_to_underwriting returns clear error when customer status is UnderwritingFailed."""
    mock_fetch.return_value = ({"status": "UnderwritingFailed"}, "")
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.send_to_underwriting.coroutine(runtime=runtime)
    assert "Error:" in result
    assert "UnderwritingFailed" in result
    assert "Tell the user:" in result
    mock_fetch.assert_called_once()


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_upload_kyc_document_mocked(mock_client_class) -> None:
    """Test upload_kyc_document reads file from file_path, POSTs then PUTs customer with kycIdProof and kycIdNumber."""
    upload_resp = MagicMock()
    upload_resp.raise_for_status = MagicMock()
    upload_resp.json.return_value = {
        "success": True,
        "data": {
            "fileUrl": "https://s3.example.com/customer-onboarding/doc.jpg",
            "fileId": "uuid-1",
        },
    }
    put_resp = MagicMock()
    put_resp.raise_for_status = MagicMock()
    put_resp.json.return_value = {"id": "cust-123"}

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=upload_resp)
    mock_client.put = AsyncMock(return_value=put_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(b"fake image content")
        file_path = f.name
    try:
        result = await tools.upload_kyc_document.coroutine(
            file_path=file_path,
            filename="pass.jpg",
            kyc_id_number="A12345678",
            runtime=runtime,
        )
        assert "uploaded" in result.lower() and "customer" in result.lower()
        mock_client.post.assert_called_once()
        post_call = mock_client.post.call_args
        assert "file-upload/single/file" in post_call[0][0]
        assert post_call[1]["files"]["file"][0] == "pass.jpg"
        assert post_call[1]["data"] == {"folder": "customer-onboarding", "fileType": "image"}
        mock_client.put.assert_called_once()
        put_call = mock_client.put.call_args
        assert "/customers/cust-123" in put_call[0][0]
        json_body = put_call[1]["json"]
        assert json_body["kycIdProof"] == "https://s3.example.com/customer-onboarding/doc.jpg"
        assert json_body["kycIdNumber"] == "A12345678"
    finally:
        Path(file_path).unlink(missing_ok=True)


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_upload_kyc_document_mocked_no_kyc_id_number(mock_client_class) -> None:
    """Test upload_kyc_document PUT body has kycIdProof only when kyc_id_number not provided."""
    upload_resp = MagicMock()
    upload_resp.raise_for_status = MagicMock()
    upload_resp.json.return_value = {
        "success": True,
        "data": {"fileUrl": "https://s3.example.com/doc.jpg"},
    }
    put_resp = MagicMock()
    put_resp.raise_for_status = MagicMock()
    put_resp.json.return_value = {"id": "cust-123"}

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=upload_resp)
    mock_client.put = AsyncMock(return_value=put_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"x")
        file_path = f.name
    try:
        await tools.upload_kyc_document.coroutine(
            file_path=file_path,
            filename="ic.png",
            runtime=runtime,
        )
        put_call = mock_client.put.call_args
        json_body = put_call[1]["json"]
        assert json_body["kycIdProof"] == "https://s3.example.com/doc.jpg"
        assert "kycIdNumber" not in json_body
    finally:
        Path(file_path).unlink(missing_ok=True)


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_upload_kyc_document_reads_from_file_path(mock_client_class) -> None:
    """Upload reads file from file_path and POSTs correct bytes; filename defaults to basename when omitted."""
    raw = b"fake image"
    upload_resp = MagicMock()
    upload_resp.raise_for_status = MagicMock()
    upload_resp.json.return_value = {
        "success": True,
        "data": {"fileUrl": "https://s3.example.com/doc.jpg"},
    }
    put_resp = MagicMock()
    put_resp.raise_for_status = MagicMock()
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=upload_resp)
    mock_client.put = AsyncMock(return_value=put_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(raw)
        file_path = f.name
    try:
        result = await tools.upload_kyc_document.coroutine(
            file_path=file_path,
            runtime=runtime,
        )
        assert "uploaded" in result.lower() or "customer" in result.lower()
        mock_client.post.assert_called_once()
        post_files = mock_client.post.call_args[1]["files"]
        assert post_files["file"][0] == Path(file_path).name
        assert post_files["file"][1] == raw
    finally:
        Path(file_path).unlink(missing_ok=True)


async def test_upload_kyc_document_missing_file_returns_error() -> None:
    """When file_path does not exist, upload_kyc_document returns a clear error."""
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await tools.upload_kyc_document.coroutine(
        file_path="/nonexistent/path/to/image.jpg",
        runtime=runtime,
    )
    assert result.startswith("Error:")
    assert "file_path" in result or "exist" in result.lower()


def test_parse_image_from_message_content_no_image_returns_none() -> None:
    """parse_image_from_message_content returns None when content has no image part."""
    assert utils.parse_image_from_message_content("plain text") is None
    assert utils.parse_image_from_message_content([{"type": "text", "text": "hello"}]) is None
    assert utils.parse_image_from_message_content([]) is None


def test_parse_image_from_message_content_image_url_data_returns_base64_and_filename() -> None:
    """parse_image_from_message_content extracts base64 and filename from image_url data URL."""
    import base64

    payload = base64.b64encode(b"fake image bytes").decode("ascii")
    content = [
        {"type": "text", "text": "here is my passport"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{payload}"}},
    ]
    result = utils.parse_image_from_message_content(content)
    assert result is not None
    b64, filename = result
    assert b64 == payload
    assert filename == "passport.jpg"


def test_parse_image_from_message_content_image_base64_returns_base64_and_filename() -> None:
    """parse_image_from_message_content extracts from standard image block with base64."""
    content = [
        {"type": "text", "text": "passport"},
        {"type": "image", "base64": "YWJjZGVm", "mime_type": "image/png"},
    ]
    result = utils.parse_image_from_message_content(content)
    assert result is not None
    b64, filename = result
    assert b64 == "YWJjZGVm"
    assert filename == "passport.png"


def test_parse_image_from_message_content_message_like_uses_content_blocks() -> None:
    """parse_image_from_message_content accepts message-like object and uses content_blocks then content."""
    # Message-like with content_blocks (e.g. LangChain message)
    message_with_blocks = MagicMock()
    message_with_blocks.content_blocks = [
        {"type": "text", "text": "passport"},
        {"type": "image", "base64": "YWI=", "mime_type": "image/jpeg"},
    ]
    message_with_blocks.content = []
    result = utils.parse_image_from_message_content(message_with_blocks)
    assert result is not None
    b64, filename = result
    assert b64 == "YWI="
    assert filename == "passport.jpg"
    # Message-like with only content (no content_blocks) still works
    message_content_only = MagicMock()
    message_content_only.content_blocks = None
    message_content_only.content = [{"type": "image", "base64": "YWJj", "mime_type": "image/png"}]
    result2 = utils.parse_image_from_message_content(message_content_only)
    assert result2 is not None
    assert result2[0] == "YWJj"
    assert result2[1] == "passport.png"


def test_replace_message_image_with_text_note_removes_image_and_adds_note() -> None:
    """When message has text + image, replace_message_image_with_text_note returns HumanMessage with only text and attachment note."""
    note = "[User attached an image; the file path is provided in the system message.]"
    msg = HumanMessage(
        content=[
            {"type": "text", "text": "Here is my passport"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}},
        ]
    )
    out = utils.replace_message_image_with_text_note(msg, note)
    assert isinstance(out, HumanMessage)
    content = out.content
    assert isinstance(content, str)
    assert "Here is my passport" in content
    assert note in content
    assert "base64" not in content and "image_url" not in content


def test_replace_message_image_with_text_note_no_image_returns_unchanged() -> None:
    """When message has no image block, replace_message_image_with_text_note returns the message unchanged."""
    msg = HumanMessage(content="Just text, no image")
    note = "[User attached an image; the file path is provided in the system message.]"
    out = utils.replace_message_image_with_text_note(msg, note)
    assert out is msg
    assert out.content == "Just text, no image"


def test_replace_message_image_with_text_note_text_only_list_unchanged() -> None:
    """When message has only text blocks (list content), no image, returns unchanged."""
    msg = HumanMessage(content=[{"type": "text", "text": "Hello"}, {"type": "text", "text": "World"}])
    out = utils.replace_message_image_with_text_note(msg, "attachment note")
    assert out is msg


def test_mime_from_extension() -> None:
    """mime_from_extension maps file extensions to MIME types."""
    assert utils.mime_from_extension(".webp") == "image/webp"
    assert utils.mime_from_extension(".png") == "image/png"
    assert utils.mime_from_extension(".jpg") == "image/jpeg"
    assert utils.mime_from_extension(".jpeg") == "image/jpeg"
    assert utils.mime_from_extension(".gif") == "image/gif"
    assert utils.mime_from_extension("") == "image/jpeg"
    assert utils.mime_from_extension(".unknown") == "image/jpeg"


def test_fix_message_image_mime_image_url() -> None:
    """fix_message_image_mime rewrites image_url data URL to use the given MIME."""
    msg = HumanMessage(
        content=[
            {"type": "text", "text": "Here is my passport"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc123"}},
        ]
    )
    out = utils.fix_message_image_mime(msg, "image/webp")
    assert isinstance(out, HumanMessage)
    parts = getattr(out, "content_blocks", None) or (out.content if isinstance(out.content, list) else [])
    assert len(parts) >= 2
    assert parts[0].get("type") == "text"
    # Provider may normalize image_url to image block; either way MIME should be image/webp
    image_part = next((p for p in parts if p.get("type") in ("image_url", "image")), None)
    assert image_part is not None
    url = (image_part.get("image_url") or {}).get("url", "") if isinstance(image_part.get("image_url"), dict) else image_part.get("url", "")
    if url:
        assert "image/webp" in url and "base64,abc123" in url
    else:
        assert image_part.get("mime_type") == "image/webp"


def test_fix_message_image_mime_image_block() -> None:
    """fix_message_image_mime sets mime_type on image block."""
    msg = HumanMessage(
        content=[
            {"type": "image", "base64": "YWJj", "mime_type": "image/jpeg"},
        ]
    )
    out = utils.fix_message_image_mime(msg, "image/png")
    assert isinstance(out, HumanMessage)
    assert isinstance(out.content, list)
    part = out.content[0]
    assert part.get("type") == "image"
    assert part.get("mime_type") == "image/png"


def test_fix_message_image_mime_no_image_returns_unchanged() -> None:
    """fix_message_image_mime returns message unchanged when there is no image block."""
    msg = HumanMessage(content="Just text")
    out = utils.fix_message_image_mime(msg, "image/webp")
    assert out is msg


def test_message_has_image() -> None:
    """message_has_image returns True when message has image block, False otherwise."""
    msg_with_image = HumanMessage(
        content=[{"type": "text", "text": "Hi"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,x"}}]
    )
    assert utils.message_has_image(msg_with_image) is True
    msg_text = HumanMessage(content="Just text")
    assert utils.message_has_image(msg_text) is False


@pytest.mark.anyio
async def test_call_model_with_image_path_and_mime_sends_fixed_mime_multimodal() -> None:
    """When path and mime are set and last message has image, call_model sends that message with fixed MIME (not text-only)."""
    content = [
        {"type": "text", "text": "Upload this passport"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc123"}},
    ]
    state = State(
        messages=[HumanMessage(content=content)],
        last_user_image_path="/tmp/upload_123.webp",
        last_user_image_mime="image/webp",
    )
    ctx = Context(user_id="u1", customer_id="c1")
    runtime = _MockRuntime(ctx)

    mock_llm = MagicMock()
    bound = AsyncMock()
    mock_llm.bind_tools.return_value = bound
    mock_aimessage = MagicMock()
    mock_aimessage.content = "I will upload the document."
    bound.ainvoke = AsyncMock(return_value=mock_aimessage)

    with patch("onboarding_agent.graph.utils.load_chat_model", return_value=mock_llm):
        await call_model(state, runtime)

    bound.ainvoke.assert_called_once()
    call_args = bound.ainvoke.call_args[0][0]
    assert len(call_args) >= 2
    user_msg = call_args[-1]
    assert isinstance(user_msg, HumanMessage)
    parts = getattr(user_msg, "content_blocks", None) or (user_msg.content if isinstance(user_msg.content, list) else [])
    image_part = next((p for p in parts if isinstance(p, dict) and p.get("type") in ("image_url", "image")), None)
    assert image_part is not None, "Message should contain image for analysis (fixed MIME)"
    url = ""
    if image_part.get("type") == "image_url":
        url = (image_part.get("image_url") or {}).get("url", "") if isinstance(image_part.get("image_url"), dict) else ""
    else:
        url = image_part.get("url", "")
    if url:
        assert url.startswith("data:image/webp;base64,"), "Image URL should have corrected MIME image/webp"
    else:
        assert image_part.get("mime_type") == "image/webp"


def test_system_prompt_structure_and_placeholders() -> None:
    """System prompt has role/welcome, response guidelines, critical rules, steps 1-6, and required placeholders."""
    assert "ROLE AND WELCOME" in prompts.SYSTEM_PROMPT or "Welcome" in prompts.SYSTEM_PROMPT
    assert "RESPONSE GUIDELINES" in prompts.SYSTEM_PROMPT or "one main action" in prompts.SYSTEM_PROMPT
    assert "Critical rules" in prompts.SYSTEM_PROMPT
    assert "create_customer" in prompts.SYSTEM_PROMPT
    assert "ask again" in prompts.SYSTEM_PROMPT or "already provided" in prompts.SYSTEM_PROMPT
    assert "Steps 1" in prompts.SYSTEM_PROMPT or "Steps 1–6" in prompts.SYSTEM_PROMPT
    assert "{user_info}" in prompts.SYSTEM_PROMPT
    assert "{time}" in prompts.SYSTEM_PROMPT
    assert "{date}" in prompts.SYSTEM_PROMPT
    assert "{conversation_context}" in prompts.SYSTEM_PROMPT
    assert "Step 1 of 6" not in prompts.SYSTEM_PROMPT
    assert "Step 2 of 6" not in prompts.SYSTEM_PROMPT
    assert "Tell the user:" in prompts.SYSTEM_PROMPT or "tool result" in prompts.SYSTEM_PROMPT


def test_summary_prompt_preserves_step_and_facts() -> None:
    """SUMMARY_PROMPT instructs to include current step, customer created, and key fields."""
    assert "step" in prompts.SUMMARY_PROMPT.lower()
    assert "customer" in prompts.SUMMARY_PROMPT.lower()
    assert "key" in prompts.SUMMARY_PROMPT.lower() or "collected" in prompts.SUMMARY_PROMPT.lower()
    assert "{messages}" in prompts.SUMMARY_PROMPT


def test_user_facing_error_helper() -> None:
    """_user_facing_error returns Error + optional Tell the user phrase for LLM to use."""
    from onboarding_agent.tools import _user_facing_error

    out = _user_facing_error("API key missing.", "Please try again later.")
    assert out.startswith("Error: ")
    assert "API key missing" in out
    assert "Tell the user: " in out
    assert "Please try again later" in out
    out_no_phrase = _user_facing_error("Something broke.", None)
    assert out_no_phrase == "Error: Something broke."
    assert "Tell the user:" not in out_no_phrase


def test_default_system_prompt_formats_with_conversation_context() -> None:
    """Default system prompt formats with user_info, conversation_context, date, and time."""
    filled = prompts.SYSTEM_PROMPT.format(
        user_info="Current user ID: u1. No customer linked.",
        conversation_context="Reminder: Use details already provided.",
        date="2025-01-15",
        time="2025-01-01T00:00:00",
    )
    assert "Current user ID: u1" in filled
    assert "Reminder: Use details already provided" in filled
    assert "2025-01-15" in filled
    assert "2025-01-01T00:00:00" in filled
