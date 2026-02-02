import os

from onboarding_agent.context import Context


def test_onboarding_context_init() -> None:
    context = Context(user_id="test-user", api_base_url="https://api.example.com")
    assert context.user_id == "test-user"
    assert context.api_base_url == "https://api.example.com"


def test_onboarding_context_init_with_env_vars() -> None:
    os.environ["API_BASE_URL"] = "https://api.test.com"
    os.environ["API_KEY"] = "test-key"
    try:
        context = Context()
        assert context.api_base_url == "https://api.test.com"
        assert context.api_key == "test-key"
    finally:
        os.environ.pop("API_BASE_URL", None)
        os.environ.pop("API_KEY", None)


def test_onboarding_context_passed_values_override_env() -> None:
    os.environ["API_BASE_URL"] = "https://env.api.com"
    try:
        context = Context(api_base_url="https://passed.api.com")
        assert context.api_base_url == "https://passed.api.com"
    finally:
        os.environ.pop("API_BASE_URL", None)


def test_onboarding_context_customer_id_from_env() -> None:
    os.environ["CUSTOMER_ID"] = "697c6737e78dceddec0ce87e"
    try:
        context = Context()
        assert context.customer_id == "697c6737e78dceddec0ce87e"
    finally:
        os.environ.pop("CUSTOMER_ID", None)


def test_onboarding_context_max_messages_and_enabled_tools() -> None:
    context = Context(
        user_id="u1",
        max_messages=20,
        enabled_tools=["get_customer", "get_customer_products"],
    )
    assert context.max_messages == 20
    assert context.enabled_tools == ["get_customer", "get_customer_products"]


def test_onboarding_context_max_messages_from_env() -> None:
    os.environ["MAX_MESSAGES"] = "50"
    try:
        context = Context()
        assert context.max_messages == 50
    finally:
        os.environ.pop("MAX_MESSAGES", None)


def test_onboarding_context_enabled_tools_from_env() -> None:
    os.environ["ENABLED_TOOLS"] = "get_customer, get_customer_products"
    try:
        context = Context()
        assert context.enabled_tools == ["get_customer", "get_customer_products"]
    finally:
        os.environ.pop("ENABLED_TOOLS", None)
