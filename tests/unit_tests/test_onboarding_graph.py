"""Unit tests for onboarding graph helpers (_build_user_info, _build_conversation_context, _tools_for_context, summarize_if_needed)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from onboarding_agent.context import Context
from onboarding_agent.graph import (
    ONBOARDING_TOOLS,
    _build_conversation_context,
    _build_user_info,
    _get_context_from_config,
    _last_message_has_image,
    _should_summarize,
    _tools_for_context,
    process_attached_kyc,
    route_after_start,
    route_after_summarize,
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
    """When state has messages, conversation_context is the do-not-re-ask reminder."""
    state: State = {"messages": [HumanMessage(content="Hi")]}
    text = _build_conversation_context(state)
    assert "Reminder" in text
    assert "already provided" in text
    assert "do not ask for them again" in text
    assert "name" in text and "email" in text and "mobile" in text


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


# --- _last_message_has_image ---


def test_last_message_has_image_empty_messages_returns_false() -> None:
    """When there are no messages, _last_message_has_image returns False."""
    state = State(messages=[])
    assert _last_message_has_image(state) is False


def test_last_message_has_image_no_image_returns_false() -> None:
    """When last message is human but has no image content, _last_message_has_image returns False."""
    state = State(messages=[HumanMessage(content="Hello, no image here.")])
    assert _last_message_has_image(state) is False


def test_last_message_has_image_with_image_returns_true() -> None:
    """When last message is human and contains image_url, _last_message_has_image returns True."""
    content = [
        {"type": "text", "text": "My passport"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"},
        },
    ]
    state = State(messages=[HumanMessage(content=content)])
    assert _last_message_has_image(state) is True


def test_last_message_has_image_non_human_returns_false() -> None:
    """When last message is not human (e.g. AI), _last_message_has_image returns False."""
    state = State(messages=[AIMessage(content="")])
    assert _last_message_has_image(state) is False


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


def test_route_after_start_returns_process_attached_kyc_when_image() -> None:
    """When last message has image and no summarization trigger, route to process_attached_kyc."""
    ctx = Context(user_id="u1", summarization_trigger_messages=None)
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}]
    state = State(messages=[HumanMessage(content=content)])
    assert route_after_start(state, _MockRuntime(ctx)) == "process_attached_kyc"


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


# --- route_after_summarize ---


def test_route_after_summarize_returns_process_attached_kyc_when_image() -> None:
    """When last message has image, route to process_attached_kyc."""
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}]
    state = State(messages=[HumanMessage(content=content)])
    assert route_after_summarize(state, None) == "process_attached_kyc"


def test_route_after_summarize_returns_call_model_when_no_image() -> None:
    """When last message has no image, route to call_model."""
    state = State(messages=[HumanMessage(content="Text only")])
    assert route_after_summarize(state, None) == "call_model"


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


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_upload_kyc_document_mocked(mock_client_class) -> None:
    """Test upload_kyc_document POSTs file then PUTs customer with kycIdProof and kycIdNumber."""
    import base64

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
    file_b64 = base64.b64encode(b"fake image content").decode("ascii")
    result = await tools.upload_kyc_document.coroutine(
        file_content_base64=file_b64,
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


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_upload_kyc_document_mocked_no_kyc_id_number(mock_client_class) -> None:
    """Test upload_kyc_document PUT body has kycIdProof only when kyc_id_number not provided."""
    import base64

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
    file_b64 = base64.b64encode(b"x").decode("ascii")
    await tools.upload_kyc_document.coroutine(
        file_content_base64=file_b64,
        filename="ic.png",
        runtime=runtime,
    )
    put_call = mock_client.put.call_args
    json_body = put_call[1]["json"]
    assert json_body["kycIdProof"] == "https://s3.example.com/doc.jpg"
    assert "kycIdNumber" not in json_body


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


async def test_process_attached_kyc_no_image_content_returns_empty() -> None:
    """process_attached_kyc returns empty dict when last message has no image content."""
    state = State(messages=[HumanMessage(content="hello")])
    runtime = _MockRuntime(Context(user_id="u1", customer_id="cust-123"))
    result = await process_attached_kyc(state, runtime)
    assert result == {}


async def test_process_attached_kyc_image_no_customer_id_adds_note() -> None:
    """process_attached_kyc adds need-customer note when image present but no customer_id."""
    import base64

    payload = base64.b64encode(b"fake").decode("ascii")
    content = [
        {"type": "text", "text": "here is my passport"},
        {"type": "image", "base64": payload, "mime_type": "image/jpeg"},
    ]
    state = State(messages=[HumanMessage(content=content)])
    runtime = _MockRuntime(Context(user_id="u1", customer_id=""))
    result = await process_attached_kyc(state, runtime)
    assert "messages" in result
    assert len(result["messages"]) == 1
    last = result["messages"][0]
    assert getattr(last, "content", "") and prompts.KYC_UPLOAD_NEED_CUSTOMER_NOTE in str(last.content)


@patch("onboarding_agent.graph.tools.upload_kyc_file", new_callable=AsyncMock)
async def test_process_attached_kyc_image_with_customer_id_uploads_and_replaces(
    mock_upload: AsyncMock,
) -> None:
    """process_attached_kyc calls upload and replaces last message with success note when customer_id set."""
    import base64

    mock_upload.return_value = "KYC document uploaded and customer updated with document URL."
    payload = base64.b64encode(b"fake image").decode("ascii")
    content = [
        {"type": "text", "text": "pls find the passport"},
        {"type": "image", "base64": payload, "mime_type": "image/jpeg"},
    ]
    state = State(messages=[HumanMessage(content=content)])
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await process_attached_kyc(state, runtime)
    assert "messages" in result
    assert len(result["messages"]) == 1
    last = result["messages"][0]
    assert prompts.KYC_UPLOAD_SUCCESS_NOTE in str(getattr(last, "content", ""))
    mock_upload.assert_called_once()
    args = mock_upload.call_args[0]
    assert len(args) >= 6
    assert args[4] == payload
    assert args[5] == "passport.jpg"


@patch("onboarding_agent.graph.tools.upload_kyc_file", new_callable=AsyncMock)
async def test_process_attached_kyc_upload_error_adds_error_note(mock_upload: AsyncMock) -> None:
    """process_attached_kyc adds error note when upload_kyc_file returns an error."""
    import base64

    mock_upload.return_value = "Error: API base URL is not configured."
    content = [
        {"type": "text", "text": "attached"},
        {"type": "image", "base64": base64.b64encode(b"x").decode("ascii"), "mime_type": "image/jpeg"},
    ]
    state = State(messages=[HumanMessage(content=content)])
    runtime = _MockRuntime(
        Context(
            user_id="u1",
            customer_id="cust-123",
            api_base_url="https://api.test.com",
            api_key="key",
        )
    )
    result = await process_attached_kyc(state, runtime)
    assert "messages" in result
    last = result["messages"][0]
    assert prompts.KYC_UPLOAD_ERROR_NOTE in str(getattr(last, "content", ""))


def test_system_prompt_structure_and_placeholders() -> None:
    """System prompt has critical rules, steps 1-6, and required placeholders including conversation_context."""
    assert "Critical rules" in prompts.SYSTEM_PROMPT
    assert "create_customer" in prompts.SYSTEM_PROMPT
    assert "ask again" in prompts.SYSTEM_PROMPT or "already provided" in prompts.SYSTEM_PROMPT
    assert "Steps 1" in prompts.SYSTEM_PROMPT or "Steps 1–6" in prompts.SYSTEM_PROMPT
    assert "{user_info}" in prompts.SYSTEM_PROMPT
    assert "{time}" in prompts.SYSTEM_PROMPT
    assert "{conversation_context}" in prompts.SYSTEM_PROMPT
    assert "Step 1 of 6" not in prompts.SYSTEM_PROMPT
    assert "Step 2 of 6" not in prompts.SYSTEM_PROMPT


def test_default_system_prompt_formats_with_conversation_context() -> None:
    """Default system prompt formats with user_info, conversation_context, and time."""
    filled = prompts.SYSTEM_PROMPT.format(
        user_info="Current user ID: u1. No customer linked.",
        conversation_context="Reminder: Use details already provided.",
        time="2025-01-01T00:00:00",
    )
    assert "Current user ID: u1" in filled
    assert "Reminder: Use details already provided" in filled
    assert "2025-01-01T00:00:00" in filled
