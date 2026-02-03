from unittest.mock import AsyncMock, patch

import pytest
import httpx
from langgraph.checkpoint.memory import InMemorySaver

from langchain_core.messages import HumanMessage

from onboarding_agent.context import Context
from onboarding_agent.graph import (
    ONBOARDING_TOOLS,
    builder,
    process_attached_kyc,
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
    """Test upload_kyc_document POSTs file then PUTs customer with kycIdProof and kycIdNumber."""
    import base64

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
async def test_process_attached_kyc_integration_mocked_http(mock_client_class) -> None:
    """Invoke process_attached_kyc with user message containing image_url data URL; mocked HTTP; assert success note."""
    import base64

    payload = base64.b64encode(b"fake passport image").decode("ascii")
    upload_resp = _make_response(
        200,
        {
            "success": True,
            "data": {
                "fileUrl": "https://s3.example.com/customer-onboarding/passport.jpg",
                "fileId": "uuid-kyc",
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

    content = [
        {"type": "text", "text": "here is my passport"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{payload}"}},
    ]
    state = State(messages=[HumanMessage(content=content)])
    runtime = _make_mock_runtime(
        api_base_url="https://api.test.com",
        api_key="key",
        user_id="user-1",
        customer_id="cust-123",
    )
    result = await process_attached_kyc(state, runtime)
    assert "messages" in result
    assert len(result["messages"]) == 1
    last = result["messages"][0]
    assert prompts.KYC_UPLOAD_SUCCESS_NOTE in str(getattr(last, "content", ""))
    mock_client.post.assert_called_once()
    mock_client.put.assert_called_once()
