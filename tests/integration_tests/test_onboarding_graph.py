import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_core.messages import AIMessage, HumanMessage

from onboarding_agent.context import Context
from onboarding_agent.graph import (
    ONBOARDING_TOOLS,
    builder,
)
from onboarding_agent import prompts
from onboarding_agent.state import State
from onboarding_agent import tools

pytestmark = pytest.mark.anyio

CONFIG = {"configurable": {"thread_id": "onboarding-thread"}}


def test_onboarding_graph_binds_create_customer() -> None:
    """Graph includes create_customer in ONBOARDING_TOOLS so the model can call it."""
    assert tools.create_customer in ONBOARDING_TOOLS


def test_onboarding_graph_binds_update_customer() -> None:
    """Graph includes update_customer in ONBOARDING_TOOLS so the model can call it when customer exists."""
    assert tools.update_customer in ONBOARDING_TOOLS


def test_onboarding_graph_binds_upload_kyc_document() -> None:
    """Graph includes upload_kyc_document in ONBOARDING_TOOLS so the model can upload KYC when customer exists."""
    assert tools.upload_kyc_document in ONBOARDING_TOOLS


def test_onboarding_graph_binds_step4_step6_tools() -> None:
    """Graph includes send_preview_email, upload_signature, send_to_underwriting, proceed_to_payment, send_payment_link_email, complete_payment."""
    assert tools.send_preview_email in ONBOARDING_TOOLS
    assert tools.upload_signature in ONBOARDING_TOOLS
    assert tools.send_to_underwriting in ONBOARDING_TOOLS
    assert tools.proceed_to_payment in ONBOARDING_TOOLS
    assert tools.send_payment_link_email in ONBOARDING_TOOLS
    assert tools.complete_payment in ONBOARDING_TOOLS


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_onboarding_graph_invokes_without_error() -> None:
    """Invoke the onboarding graph with a simple message; assert it completes."""
    graph_with_checkpointer = builder.compile(checkpointer=InMemorySaver())
    context = Context(
        user_id="test-user",
        api_base_url="https://api.test.com",
        customer_id="cust-123",
    )
    result = await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "Hi, I'd like to start my insurance onboarding.")]},
        CONFIG,
        context=context,
    )
    assert "messages" in result
    assert len(result["messages"]) > 0


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_onboarding_graph_first_reply_is_welcoming() -> None:
    """On first user message, assistant reply is a greeting and mentions steps or getting started."""
    graph_with_checkpointer = builder.compile(checkpointer=InMemorySaver())
    context = Context(
        user_id="test-user-first-reply",
        api_base_url="https://api.test.com",
        customer_id="",
    )
    config = {"configurable": {"thread_id": "onboarding-first-reply-welcome"}}
    result = await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "Hello")]},
        config,
        context=context,
    )
    assert "messages" in result
    assert len(result["messages"]) > 0
    last_msg = result["messages"][-1]
    text = (getattr(last_msg, "content", None) or str(last_msg)).lower()
    # First-turn hint asks for greeting, 6-step flow, and first piece of info
    assert (
        "step" in text or "hello" in text or "hi" in text or "welcome" in text or "start" in text or "help" in text
    ), f"Expected first reply to be welcoming or mention steps, got: {text!r}"


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_onboarding_graph_invokes_without_customer_id() -> None:
    """Invoke with no customer_id; graph completes with create_customer, get_customer_products, and generate_image bound."""
    graph_with_checkpointer = builder.compile(checkpointer=InMemorySaver())
    context = Context(
        user_id="test-user",
        api_base_url="https://api.test.com",
        customer_id="",
    )
    result = await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "I'd like to register as a new customer.")]},
        {"configurable": {"thread_id": "onboarding-no-customer"}},
        context=context,
    )
    assert "messages" in result
    assert len(result["messages"]) > 0


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_onboarding_graph_multi_turn_remembers_context() -> None:
    """Send two messages in the same thread; second response should reflect the first (short-term memory)."""
    graph_with_checkpointer = builder.compile(checkpointer=InMemorySaver())
    context = Context(
        user_id="test-user",
        api_base_url="https://api.test.com",
        customer_id="cust-123",
    )
    # First message: introduce name
    await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "Hi! I'm Bob, I'd like to start my insurance onboarding.")]},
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
    assert "bob" in text.lower(), f"Expected response to recall name 'Bob', got: {text!r}"


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_onboarding_graph_summarization_shortens_messages() -> None:
    """With summarization trigger set and many messages, state.messages is shortened after run."""
    from langchain_core.messages import HumanMessage

    graph_with_checkpointer = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "onboarding-summarization-thread"}}
    context = Context(
        user_id="test-user",
        api_base_url="https://api.test.com",
        customer_id="cust-123",
        summarization_trigger_messages=5,
        summarization_keep_messages=2,
    )
    # Start with more messages than trigger so summarization runs
    initial_messages = [HumanMessage(content=f"Message {i}") for i in range(7)]
    result = await graph_with_checkpointer.ainvoke(
        {"messages": initial_messages},
        config,
        context=context,
    )
    assert "messages" in result
    # After summarization: one summary message + keep_messages (2) + one new AI response
    # So we expect fewer messages than we started with (7)
    assert len(result["messages"]) < 7
    # Should contain a summary-style message
    contents = [
        getattr(m, "content", "") or ""
        for m in result["messages"]
        if hasattr(m, "content")
    ]
    assert any("summary" in c.lower() for c in contents)


@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; graph invoke requires LLM",
)
async def test_onboarding_graph_time_travel_resume_from_checkpoint() -> None:
    """Run graph, get state history, select an earlier checkpoint, resume from it; assert run completes."""
    graph_with_checkpointer = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "onboarding-time-travel-thread"}}
    context = Context(
        user_id="test-user",
        api_base_url="https://api.test.com",
        customer_id="cust-123",
    )
    await graph_with_checkpointer.ainvoke(
        {"messages": [("user", "Hi, I'd like to start my insurance onboarding.")]},
        config,
        context=context,
    )
    states = list(graph_with_checkpointer.get_state_history(config))
    assert len(states) >= 2, "expected at least two checkpoints after one invoke"
    selected = states[1]
    new_config = selected.config
    result = await graph_with_checkpointer.ainvoke(None, new_config, context=context)
    assert "messages" in result
    assert len(result["messages"]) > 0


def _make_response(status: int, json_body: dict) -> httpx.Response:
    """Build an httpx.Response that has request set so raise_for_status() works."""
    req = httpx.Request("GET", "https://api.test.com/")
    return httpx.Response(status, request=req, json=json_body)


def _make_mock_runtime(**context_kw) -> object:
    """Build a minimal mock ToolRuntime with .context for direct tool calls in tests."""
    class MockToolRuntime:
        def __init__(self, ctx: Context) -> None:
            self.context = ctx
    return MockToolRuntime(Context(**context_kw))


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_onboarding_tools_with_mocked_http(mock_client_class) -> None:
    """Call get_customer (runtime.context) and get_customer_products with mocked httpx."""
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(
        return_value=_make_response(
            200,
            {"id": "cust-123", "name": "Jane Doe", "email": "jane@example.com"},
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="test-key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.get_customer.coroutine(runtime=runtime)
    assert "Jane Doe" in result or "cust-123" in result

    empty_runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="test-key",
        user_id="user-1",
        customer_id="",
    )
    empty_customer_result = await tools.get_customer.coroutine(runtime=empty_runtime)
    assert "Customer ID is not configured" in empty_customer_result or "CUSTOMER_ID" in empty_customer_result

    result2 = await tools.get_customer_products.coroutine(
        page=1,
        limit=10,
        runtime=runtime,
    )
    assert "cust-123" in result2 or "Jane Doe" in result2 or "products" in result2.lower() or "{}" in result2


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_get_customer_products_mocked(mock_client_class) -> None:
    """Test get_customer_products returns paginated product data."""
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(
        return_value=_make_response(
            200,
            {
                "success": True,
                "data": {
                    "products": [{"name": "LadyCare", "eligibility": "Female 18-60"}],
                    "page": 1,
                    "limit": 10,
                },
            },
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
    )
    result = await tools.get_customer_products.coroutine(
        page=1,
        limit=10,
        runtime=runtime,
    )
    assert "LadyCare" in result or "products" in result


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_get_customer_products_with_personalization_params_mocked(mock_client_class) -> None:
    """Test get_customer_products includes optional query params (gender, ageRange, occupationCategory, priority, riskProfile) in URL."""
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(
        return_value=_make_response(
            200,
            {"success": True, "data": {"customerProducts": [], "total": 0}},
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
    )
    await tools.get_customer_products.coroutine(
        page=1,
        limit=10,
        gender="female",
        occupation_category="Professionals",
        risk_profile="Moderate",
        runtime=runtime,
    )
    mock_client.get.assert_called_once()
    url = mock_client.get.call_args[0][0]
    assert "gender=" in url or "gender%3D" in url
    assert "occupationCategory=" in url or "occupationCategory%3D" in url
    assert "riskProfile=" in url or "riskProfile%3D" in url


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_create_customer_mocked(mock_client_class) -> None:
    """Test create_customer sends POST to .../customers with correct body and returns response."""
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(
        return_value=_make_response(
            201,
            {"id": "new-cust-456", "fullName": "Akash Immanuel", "emailId": "akash@example.com"},
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
    )
    result = await tools.create_customer.coroutine(
        full_name="Akash Immanuel",
        email_id="akash@example.com",
        mobile_number="918838260063",
        dob="1998-01-12",
        is_proposer_same_as_life_insured=True,
        kyc_authentication_ckyc="Passport",
        runtime=runtime,
    )
    assert "new-cust-456" in result or "Akash Immanuel" in result
    mock_client.post.assert_called_once()
    call_kwargs = mock_client.post.call_args[1]
    assert call_kwargs["json"]["fullName"] == "Akash Immanuel"
    assert call_kwargs["json"]["emailId"] == "akash@example.com"
    assert call_kwargs["json"]["mobileNumber"] == "918838260063"
    assert call_kwargs["json"]["dob"] == "1998-01-12"
    assert call_kwargs["json"]["isProposerSameAsLifeInsured"] is True
    assert call_kwargs["json"]["kycAuthenticationCKYC"] == "Passport"
    assert call_kwargs["json"]["status"] == "InProgress"
    assert call_kwargs["json"]["currency"] == "VND"
    assert call_kwargs["json"]["smokingStatus"] == "no"
    assert "/customers" in mock_client.post.call_args[0][0]


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_update_customer_mocked(mock_client_class) -> None:
    """Test update_customer sends PUT to .../customers/{customerId} with correct body."""
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(
        return_value=_make_response(
            200,
            {"id": "cust-123", "fullName": "Rahul Sharma", "occupation": "Professionals"},
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        occupation="Professionals",
        priority_based_on_needs="Protection",
        risk_profile="Medium",
    )
    assert "cust-123" in result or "Rahul" in result or "Professionals" in result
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
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(
        return_value=_make_response(
            200,
            {
                "id": "cust-123",
                "residentialAddress": {"state": "Camiguin", "city": "city-id", "telephone": "01231823123"},
                "paymentFrequency": "Annual",
            },
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        residential_address_state="Camiguin",
        residential_address_city="city-id",
        residential_address_telephone="01231823123",
        payment_frequency="Annual",
    )
    assert "cust-123" in result or "Annual" in result
    call_args = mock_client.put.call_args
    json_body = call_args[1]["json"]
    assert json_body["residentialAddress"]["state"] == "Camiguin"
    assert json_body["residentialAddress"]["city"] == "city-id"
    assert json_body["residentialAddress"]["telephone"] == "01231823123"
    assert json_body["paymentFrequency"] == "Annual"


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_update_customer_product_with_plan_mocked(mock_client_class) -> None:
    """Test update_customer sends productWithPlan in PUT body when product_with_plan JSON is provided."""
    product_json = '{"productName":"M-Health (Male)","gender":"male","eligibility":"Age 1 month - 60 years","coverage":[],"coverageLimits":{},"sumInsured":"RM 20,000 – RM 250,000","riders":[],"plans":[]}'
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(
        return_value=_make_response(
            200,
            {"id": "cust-123", "productWithPlan": {"productName": "M-Health (Male)"}},
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        product_with_plan=product_json,
    )
    assert "cust-123" in result or "M-Health" in result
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
async def test_update_customer_step3_and_step5_mocked(mock_client_class) -> None:
    """Test update_customer sends Step 3 (policyTerm, premium) and Step 5 (acceptedTermsAndConditions, eSignature) in PUT body."""
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(
        return_value=_make_response(
            200,
            {
                "id": "cust-123",
                "policyTerm": 30,
                "premium": 1500000,
                "acceptedTermsAndConditions": True,
                "eSignature": "https://storage.example.com/sig.png",
            },
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.update_customer.coroutine(
        runtime=runtime,
        policy_term=30,
        premium_frequency="Annual",
        premium=1500000,
        sum_insured="RM 250,000",
        accepted_terms_and_conditions=True,
        e_signature="https://storage.example.com/sig.png",
        e_signature_date="2025-02-03T10:00:00.000Z",
    )
    assert "cust-123" in result
    call_args = mock_client.put.call_args
    json_body = call_args[1]["json"]
    assert json_body["policyTerm"] == 30
    assert json_body["premiumFrequency"] == "Annual"
    assert json_body["premium"] == 1500000
    assert json_body["sumInsured"] == "RM 250,000"
    assert json_body["acceptedTermsAndConditions"] is True
    assert json_body["eSignature"] == "https://storage.example.com/sig.png"
    assert json_body["eSignatureDate"] == "2025-02-03T10:00:00.000Z"


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_send_to_underwriting_mocked(mock_client_class) -> None:
    """Test send_to_underwriting POSTs to .../create-application with empty body."""
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(
        return_value=_make_response(200, {"data": {"status": "InProgress"}})
    )
    mock_client.post = AsyncMock(
        return_value=_make_response(200, {"message": "Undertaking record created successfully"})
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.send_to_underwriting.coroutine(runtime=runtime)
    assert "underwriting" in result.lower() or "success" in result.lower()
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert "create-application" in call_args[0][0]
    assert call_args[1]["json"] == {}


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_proceed_to_payment_mocked(mock_client_class) -> None:
    """Test proceed_to_payment PUTs customer with status PendingPayment."""
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(
        return_value=_make_response(200, {"data": {"status": "Approved"}})
    )
    mock_client.put = AsyncMock(
        return_value=_make_response(200, {"id": "cust-123", "status": "PendingPayment"})
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.proceed_to_payment.coroutine(runtime=runtime)
    assert "PendingPayment" in result or "payment" in result.lower()
    mock_client.put.assert_called_once()
    assert mock_client.put.call_args[1]["json"] == {"status": "PendingPayment"}


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_complete_payment_mocked(mock_client_class) -> None:
    """Test complete_payment PUTs customer with paymentCompleted, paymentDate, status Active."""
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(
        return_value=_make_response(200, {"data": {"status": "PendingPayment"}})
    )
    mock_client.put = AsyncMock(
        return_value=_make_response(200, {"id": "cust-123", "status": "Active"})
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await tools.complete_payment.coroutine(runtime=runtime)
    assert "Active" in result or "complete" in result.lower()
    mock_client.put.assert_called_once()
    json_body = mock_client.put.call_args[1]["json"]
    assert json_body["paymentCompleted"] is True
    assert json_body["status"] == "Active"
    assert "paymentDate" in json_body


@patch("onboarding_agent.tools.httpx.AsyncClient")
async def test_upload_kyc_document_mocked(mock_client_class) -> None:
    """Test upload_kyc_document reads file from file_path, POSTs then PUTs customer with kycIdProof and kycIdNumber."""
    upload_resp = _make_response(
        200,
        {
            "success": True,
            "data": {
                "fileUrl": "https://s3.example.com/customer-onboarding/doc.jpg",
                "fileId": "uuid-1",
            },
        },
    )
    put_resp = _make_response(200, {"id": "cust-123"})

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=upload_resp)
    mock_client.put = AsyncMock(return_value=put_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client_class.return_value = mock_client

    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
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


def _make_hitl_test_state_with_send_to_underwriting():
    """State that ends with an AIMessage with a send_to_underwriting tool call (HITL tool)."""
    return {
        "messages": [
            HumanMessage(content="Send my application to underwriting."),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "hitl-test-tc-1",
                        "name": "send_to_underwriting",
                        "args": {},
                    },
                ],
            ),
        ],
    }


@pytest.mark.anyio
async def test_onboarding_graph_hitl_interrupt_and_resume_approve() -> None:
    """With checkpointer and explicit HITL policy, a send_to_underwriting tool call triggers interrupt; resume with approve runs the tool."""
    from langgraph.graph import END, START, StateGraph

    from onboarding_agent import hitl
    from onboarding_agent.graph import hitl_gate, route_after_hitl

    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__.return_value = mock_client
        mock_client.post.return_value = AsyncMock(
            status_code=200,
            json=AsyncMock(return_value={"success": True, "message": "Application sent"}),
        )
        mock_client.post.return_value.raise_for_status = AsyncMock()
        mock_client.get.return_value = AsyncMock(
            status_code=200,
            json=AsyncMock(return_value={"data": {"id": "cust-hitl-123", "status": "InProgress"}, "success": True}),
        )
        mock_client.get.return_value.raise_for_status = AsyncMock()

        def _route_to_test_ends(state):
            n = route_after_hitl(state)
            return "end_model" if n == "call_model" else "end_execute"

        hitl_builder = StateGraph(State, context_schema=Context)
        hitl_builder.add_node("hitl_gate", hitl_gate)
        hitl_builder.add_edge(START, "hitl_gate")
        hitl_builder.add_conditional_edges("hitl_gate", _route_to_test_ends, ["end_execute", "end_model"])
        hitl_builder.add_node("end_execute", lambda s: {})
        hitl_builder.add_node("end_model", lambda s: {})
        hitl_builder.add_edge("end_execute", END)
        hitl_builder.add_edge("end_model", END)
        graph_with_checkpointer = hitl_builder.compile(checkpointer=InMemorySaver())

        config = {"configurable": {"thread_id": "onboarding-hitl-thread"}}
        context = Context(
            user_id="hitl-user",
            api_base_url="https://api.test.com",
            customer_id="cust-hitl-123",
            hitl_tools=hitl.HITL_POLICY,
        )
        result = await graph_with_checkpointer.ainvoke(
            _make_hitl_test_state_with_send_to_underwriting(),
            config,
            context=context,
        )
        assert "__interrupt__" in result
        interrupt_value = result["__interrupt__"]
        assert interrupt_value
        payload = getattr(interrupt_value[0], "value", interrupt_value[0])
        if isinstance(payload, list):
            payload = payload[0].value if payload else {}
        assert "action_requests" in payload
        assert "review_configs" in payload
        action_requests = payload["action_requests"]
        review_configs = payload["review_configs"]
        assert len(action_requests) >= 1
        assert len(review_configs) >= 1
        assert action_requests[0]["name"] == "send_to_underwriting"
        assert "id" in action_requests[0]
        assert "arguments" in action_requests[0]
        assert "description" in action_requests[0]
        assert review_configs[0]["action_name"] == "send_to_underwriting"
        assert set(review_configs[0]["allowed_decisions"]) >= {"approve", "edit", "reject"}

        result2 = await graph_with_checkpointer.ainvoke(
            Command(resume=[{"type": "approve"}]),
            config,
            context=context,
        )
        assert "__interrupt__" not in result2 or not result2.get("__interrupt__")
        messages = result2.get("messages") or []
        tool_messages = [m for m in messages if getattr(m, "tool_call_id", None)]
        assert any(
            getattr(m, "tool_call_id", None) == "hitl-test-tc-1" for m in tool_messages
        ), f"Expected ToolMessage for hitl-test-tc-1 in {messages}"


@pytest.mark.anyio
async def test_onboarding_graph_hitl_disabled_when_policy_empty() -> None:
    """When context.hitl_tools={}, no interrupt; hitl_gate returns {} and routes to execute_tools path."""
    from langgraph.graph import END, START, StateGraph

    from onboarding_agent.graph import hitl_gate, route_after_hitl

    def _route_to_test_ends(state):
        n = route_after_hitl(state)
        return "end_model" if n == "call_model" else "end_execute"

    hitl_builder = StateGraph(State, context_schema=Context)
    hitl_builder.add_node("hitl_gate", hitl_gate)
    hitl_builder.add_edge(START, "hitl_gate")
    hitl_builder.add_conditional_edges("hitl_gate", _route_to_test_ends, ["end_execute", "end_model"])
    hitl_builder.add_node("end_execute", lambda s: {})
    hitl_builder.add_node("end_model", lambda s: {})
    hitl_builder.add_edge("end_execute", END)
    hitl_builder.add_edge("end_model", END)
    graph_with_checkpointer = hitl_builder.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "onboarding-hitl-disabled-thread"}}
    context = Context(
        user_id="hitl-user",
        api_base_url="https://api.test.com",
        customer_id="",
        hitl_tools={},
    )
    result = await graph_with_checkpointer.ainvoke(
        _make_hitl_test_state_with_send_to_underwriting(),
        config,
        context=context,
    )
    assert "__interrupt__" not in result or not result.get("__interrupt__")


@pytest.mark.anyio
async def test_onboarding_graph_hitl_default_no_interrupt() -> None:
    """When context.hitl_tools is None (default), no interrupt; hitl_gate returns {} and routes to execute_tools."""
    from langgraph.graph import END, START, StateGraph

    from onboarding_agent.graph import hitl_gate, route_after_hitl

    def _route_to_test_ends(state):
        n = route_after_hitl(state)
        return "end_model" if n == "call_model" else "end_execute"

    hitl_builder = StateGraph(State, context_schema=Context)
    hitl_builder.add_node("hitl_gate", hitl_gate)
    hitl_builder.add_edge(START, "hitl_gate")
    hitl_builder.add_conditional_edges("hitl_gate", _route_to_test_ends, ["end_execute", "end_model"])
    hitl_builder.add_node("end_execute", lambda s: {})
    hitl_builder.add_node("end_model", lambda s: {})
    hitl_builder.add_edge("end_execute", END)
    hitl_builder.add_edge("end_model", END)
    graph_with_checkpointer = hitl_builder.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "onboarding-hitl-default-no-interrupt-thread"}}
    context = Context(
        user_id="hitl-user",
        api_base_url="https://api.test.com",
        customer_id="",
    )
    result = await graph_with_checkpointer.ainvoke(
        _make_hitl_test_state_with_send_to_underwriting(),
        config,
        context=context,
    )
    assert "__interrupt__" not in result or not result.get("__interrupt__")


def _get_hitl_interrupt_payload(result: dict) -> dict:
    """Extract the HITL interrupt payload from invoke result (handles list or single value)."""
    interrupt_value = result.get("__interrupt__")
    if not interrupt_value:
        return {}
    first = interrupt_value[0] if isinstance(interrupt_value, list) else interrupt_value
    payload = getattr(first, "value", first)
    if hasattr(payload, "value"):
        payload = payload.value
    if isinstance(payload, list) and payload:
        payload = getattr(payload[0], "value", payload[0])
    return payload if isinstance(payload, dict) else {}


@pytest.mark.anyio
async def test_onboarding_graph_hitl_interrupt_and_resume_reject() -> None:
    """With checkpointer and explicit HITL policy, interrupt then resume with reject; ToolMessage has rejection, no tool executed."""
    from langgraph.graph import END, START, StateGraph

    from onboarding_agent import hitl
    from onboarding_agent.graph import hitl_gate, route_after_hitl

    def _route_to_test_ends(state):
        n = route_after_hitl(state)
        return "end_model" if n == "call_model" else "end_execute"

    hitl_builder = StateGraph(State, context_schema=Context)
    hitl_builder.add_node("hitl_gate", hitl_gate)
    hitl_builder.add_edge(START, "hitl_gate")
    hitl_builder.add_conditional_edges("hitl_gate", _route_to_test_ends, ["end_execute", "end_model"])
    hitl_builder.add_node("end_execute", lambda s: {})
    hitl_builder.add_node("end_model", lambda s: {})
    hitl_builder.add_edge("end_execute", END)
    hitl_builder.add_edge("end_model", END)
    graph_with_checkpointer = hitl_builder.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "onboarding-hitl-reject-thread"}}
    context = Context(
        user_id="hitl-user",
        api_base_url="https://api.test.com",
        customer_id="",
        hitl_tools=hitl.HITL_POLICY,
    )
    result = await graph_with_checkpointer.ainvoke(
        _make_hitl_test_state_with_send_to_underwriting(),
        config,
        context=context,
    )
    payload = _get_hitl_interrupt_payload(result)
    assert payload.get("action_requests"), "Expected interrupt with action_requests"
    assert payload["action_requests"][0]["name"] == "send_to_underwriting"

    result2 = await graph_with_checkpointer.ainvoke(
        Command(resume=[{"type": "reject", "message": "Do not send yet."}]),
        config,
        context=context,
    )
    assert "__interrupt__" not in result2 or not result2.get("__interrupt__")
    messages = result2.get("messages") or []
    tool_messages = [m for m in messages if getattr(m, "tool_call_id", None)]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "hitl-test-tc-1"
    assert "rejected" in tool_messages[0].content.lower()
    assert "Do not send yet" in tool_messages[0].content
    # No successful tool execution (no API call); content is rejection feedback only
    assert "Human rejected" in tool_messages[0].content


@pytest.mark.anyio
async def test_onboarding_graph_hitl_interrupt_and_resume_edit() -> None:
    """With checkpointer and explicit HITL policy, interrupt then resume with edit; tool runs with edited args."""
    from langgraph.graph import END, START, StateGraph

    from onboarding_agent import hitl
    from onboarding_agent.graph import hitl_gate, route_after_hitl

    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__.return_value = mock_client
        mock_post_resp = MagicMock()
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = {"success": True, "message": "Application sent to underwriting"}
        mock_post_resp.raise_for_status = lambda: None
        mock_client.post.return_value = mock_post_resp
        mock_get_resp = MagicMock()
        mock_get_resp.status_code = 200
        mock_get_resp.json.return_value = {"data": {"id": "cust-hitl-edit-456", "status": "InProgress"}, "success": True}
        mock_get_resp.raise_for_status = lambda: None
        mock_client.get.return_value = mock_get_resp

        def _route_to_test_ends(state):
            n = route_after_hitl(state)
            return "end_model" if n == "call_model" else "end_execute"

        hitl_builder = StateGraph(State, context_schema=Context)
        hitl_builder.add_node("hitl_gate", hitl_gate)
        hitl_builder.add_edge(START, "hitl_gate")
        hitl_builder.add_conditional_edges("hitl_gate", _route_to_test_ends, ["end_execute", "end_model"])
        hitl_builder.add_node("end_execute", lambda s: {})
        hitl_builder.add_node("end_model", lambda s: {})
        hitl_builder.add_edge("end_execute", END)
        hitl_builder.add_edge("end_model", END)
        graph_with_checkpointer = hitl_builder.compile(checkpointer=InMemorySaver())

        config = {"configurable": {"thread_id": "onboarding-hitl-edit-thread"}}
        context = Context(
            user_id="hitl-user",
            api_base_url="https://api.test.com",
            customer_id="cust-hitl-edit-456",
            hitl_tools=hitl.HITL_POLICY,
        )
        result = await graph_with_checkpointer.ainvoke(
            _make_hitl_test_state_with_send_to_underwriting(),
            config,
            context=context,
        )
        payload = _get_hitl_interrupt_payload(result)
        assert payload.get("action_requests")
        assert payload["action_requests"][0]["name"] == "send_to_underwriting"

        result2 = await graph_with_checkpointer.ainvoke(
            Command(
                resume=[
                    {
                        "type": "edit",
                        "edited_action": {"name": "send_to_underwriting", "args": {}},
                    }
                ]
            ),
            config,
            context=context,
        )
        assert "__interrupt__" not in result2 or not result2.get("__interrupt__")
        messages = result2.get("messages") or []
        tool_messages = [m for m in messages if getattr(m, "tool_call_id", None)]
        hitl_tool_msg = next(
            (m for m in tool_messages if getattr(m, "tool_call_id", None) == "hitl-test-tc-1"),
            None,
        )
        assert hitl_tool_msg is not None, f"Expected ToolMessage for hitl-test-tc-1 in {messages}"
        assert "Application sent to underwriting" in (hitl_tool_msg.content or "") or "success" in (hitl_tool_msg.content or "").lower()


