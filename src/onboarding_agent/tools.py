"""Define the onboarding agent's API tools."""

import json
import logging
import os
from typing import Any

import httpx
from openai import AsyncOpenAI

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from onboarding_agent.context import Context

logger = logging.getLogger(__name__)


def _api_headers(
    api_key: str,
    user_id: str,
) -> dict[str, str]:
    """Build shared headers for Salesverse API (get_customer, get_customer_products, create_customer, update_customer)."""
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if user_id:
        headers["currentuser"] = json.dumps({"id": user_id})
    return headers


@tool
async def get_customer(
    runtime: ToolRuntime[Context],
) -> str:
    """Fetch the current customer's data from the backend API.

    The customer ID comes from config; call this when you need to load
    the current customer's profile. Do not ask the user for a customer ID.
    """
    ctx = runtime.context
    api_base_url = ctx.api_base_url
    api_key = ctx.api_key
    user_id = ctx.user_id
    customer_id = ctx.customer_id
    if not api_base_url:
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    headers = _api_headers(api_key, user_id)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            return json.dumps(resp.json())
    except httpx.HTTPStatusError as e:
        return f"API error {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error fetching customer: {e!s}"


@tool
async def get_customer_products(
    page: int = 1,
    limit: int = 10,
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Fetch available insurance products from the backend API.

    Use this when the user asks about products, plans, or options.
    page and limit control pagination (optional).

    Args:
        page: Page number (default 1).
        limit: Number of items per page (default 10).
    """
    ctx = runtime.context
    api_base_url = ctx.api_base_url
    api_key = ctx.api_key
    user_id = ctx.user_id
    if not api_base_url:
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    url = f"{api_base_url.rstrip('/')}/customer-products?page={page}&limit={limit}"
    headers = _api_headers(api_key, user_id)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            result = json.dumps(resp.json())
            logger.info("Customer products: %s", result)
            return result
    except httpx.HTTPStatusError as e:
        return f"API error {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error fetching customer products: {e!s}"


@tool
async def create_customer(
    full_name: str,
    email_id: str,
    mobile_number: str,
    dob: str,
    is_proposer_same_as_life_insured: bool,
    kyc_authentication_ckyc: str,
    *,
    runtime: ToolRuntime[Context],
    gender: str | None = None,
    kyc_id_number: str | None = None,
) -> str:
    """Create a new customer in the backend API.

    Use when the user wants to register as a new customer. Obtain a KYC document
    (passport or IC) from the user before calling. Collect fullName, email,
    mobile number, date of birth, whether proposer is same as life insured,
    and KYC document type (e.g. Passport) before calling.

    Args:
        full_name: Customer's full name.
        email_id: Customer's email address.
        mobile_number: Customer's mobile number (e.g. 918838260063).
        dob: Date of birth in YYYY-MM-DD format (e.g. 1998-01-12).
        is_proposer_same_as_life_insured: True if proposer and life insured are the same.
        kyc_authentication_ckyc: KYC document type (e.g. Passport).
        gender: Optional; male, female, or other.
        kyc_id_number: Optional; ID number from KYC document.
    """
    ctx = runtime.context
    api_base_url = ctx.api_base_url
    api_key = ctx.api_key
    user_id = ctx.user_id
    if not api_base_url:
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    url = f"{api_base_url.rstrip('/')}/customers"
    headers = _api_headers(api_key, user_id)
    body: dict[str, Any] = {
        "fullName": full_name,
        "emailId": email_id,
        "mobileNumber": mobile_number,
        "dob": dob,
        "isProposerSameAsLifeInsured": is_proposer_same_as_life_insured,
        "kycAuthenticationCKYC": kyc_authentication_ckyc,
    }
    if gender is not None:
        body["gender"] = gender
    if kyc_id_number is not None:
        body["kycIdNumber"] = kyc_id_number
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url, headers=headers, json=body, timeout=30.0
            )
            resp.raise_for_status()
            result = json.dumps(resp.json())
            logger.info("Create customer response: %s", result)
            return result
    except httpx.HTTPStatusError as e:
        return f"API error {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error creating customer: {e!s}"


@tool
async def update_customer(
    *,
    runtime: ToolRuntime[Context],
    full_name: str | None = None,
    email_id: str | None = None,
    mobile_number: str | None = None,
    occupation: str | None = None,
    priority_based_on_needs: str | None = None,
    risk_profile: str | None = None,
    is_proposer_same_as_life_insured: bool | None = None,
    dob: str | None = None,
    age: int | None = None,
    gender: str | None = None,
    kyc_authentication_ckyc: str | None = None,
    kyc_id_number: str | None = None,
    kyc_id_proof: str | None = None,
    nationality: str | None = None,
    residential_address_state: str | None = None,
    residential_address_city: str | None = None,
    residential_address_telephone: str | None = None,
    payment_frequency: str | None = None,
) -> str:
    """Update an existing customer in the backend API.

    Use after Phase 1 to save full basic and KYC data (e.g. kycIdProof, nationality),
    after Phase 2 to save occupation, priorityBasedOnNeeds, and riskProfile,
    and later for address (residentialAddress) and payment frequency.
    Customer ID comes from config; do not ask the user for it.
    Send only the fields you have collected (partial updates are supported).

    Args:
        full_name: Customer's full name.
        email_id: Customer's email address.
        mobile_number: Customer's mobile number.
        occupation: Occupation category.
        priority_based_on_needs: Investment or Protection.
        risk_profile: Low, Medium, or High.
        is_proposer_same_as_life_insured: True if proposer and life insured are the same.
        dob: Date of birth in YYYY-MM-DD format.
        age: Age in years.
        gender: male, female, or other.
        kyc_authentication_ckyc: KYC document type (e.g. Passport).
        kyc_id_number: ID number from KYC document.
        kyc_id_proof: URL of uploaded KYC image (e.g. S3).
        nationality: Nationality.
        residential_address_state: State for residential address.
        residential_address_city: City for residential address.
        residential_address_telephone: Telephone for residential address.
        payment_frequency: e.g. Annual, Monthly, Quarterly.
    """
    ctx = runtime.context
    api_base_url = ctx.api_base_url
    api_key = ctx.api_key
    user_id = ctx.user_id
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID to update a customer."
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    headers = _api_headers(api_key, user_id)
    body: dict[str, Any] = {}
    if full_name is not None:
        body["fullName"] = full_name
    if email_id is not None:
        body["emailId"] = email_id
    if mobile_number is not None:
        body["mobileNumber"] = mobile_number
    if occupation is not None:
        body["occupation"] = occupation
    if priority_based_on_needs is not None:
        body["priorityBasedOnNeeds"] = priority_based_on_needs
    if risk_profile is not None:
        body["riskProfile"] = risk_profile
    if is_proposer_same_as_life_insured is not None:
        body["isProposerSameAsLifeInsured"] = is_proposer_same_as_life_insured
    if dob is not None:
        body["dob"] = dob
    if age is not None:
        body["age"] = age
    if gender is not None:
        body["gender"] = gender
    if kyc_authentication_ckyc is not None:
        body["kycAuthenticationCKYC"] = kyc_authentication_ckyc
    if kyc_id_number is not None:
        body["kycIdNumber"] = kyc_id_number
    if kyc_id_proof is not None:
        body["kycIdProof"] = kyc_id_proof
    if nationality is not None:
        body["nationality"] = nationality
    if (
        residential_address_state is not None
        or residential_address_city is not None
        or residential_address_telephone is not None
    ):
        body["residentialAddress"] = {}
        if residential_address_state is not None:
            body["residentialAddress"]["state"] = residential_address_state
        if residential_address_city is not None:
            body["residentialAddress"]["city"] = residential_address_city
        if residential_address_telephone is not None:
            body["residentialAddress"]["telephone"] = residential_address_telephone
    if payment_frequency is not None:
        body["paymentFrequency"] = payment_frequency
    if not body:
        return "Error: Provide at least one field to update."
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.put(
                url, headers=headers, json=body, timeout=30.0
            )
            resp.raise_for_status()
            result = json.dumps(resp.json())
            logger.info("Update customer response: %s", result)
            return result
    except httpx.HTTPStatusError as e:
        return f"API error {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error updating customer: {e!s}"


def _is_gpt_image_model(model: str) -> bool:
    """Return True if model is a GPT Image model (supports quality, output_format, background)."""
    return model in ("gpt-image-1", "gpt-image-1-mini")


@tool
async def generate_image(
    prompt: str,
    *,
    runtime: ToolRuntime[Context],
    size: str = "1024x1024",
    model: str = "dall-e-3",
    quality: str | None = None,
    output_format: str | None = None,
    output_compression: int | None = None,
    background: str | None = None,
    response_format: str = "url",
) -> str:
    """Generate an image from a text description using OpenAI (DALL·E or GPT Image).

    Use when the user asks for an image, illustration, diagram, or logo.
    The prompt should be a clear text description of what to draw.

    Prompting tips: Use terms like "draw" or "edit" for best results. For combining
    images, say "edit the first image by adding this element" rather than "combine"
    or "merge".

    Supported models: dall-e-3, dall-e-2, gpt-image-1, gpt-image-1-mini. Options
    quality, output_format, output_compression, and background apply only to
    gpt-image-1 and gpt-image-1-mini.

    Args:
        prompt: Text description of the image to generate.
        size: Image size (e.g. 1024x1024, 1792x1024 for dall-e-3; 1536x1024, auto for gpt-image-1). Default 1024x1024.
        model: Model to use (dall-e-3, dall-e-2, gpt-image-1, gpt-image-1-mini). Default dall-e-3.
        quality: Quality level. For gpt-image-1: low, medium, high, auto. For dall-e-3: hd, standard. Omit for default.
        output_format: Output format (png, jpeg, webp). gpt-image-1 only.
        output_compression: Compression 0-100 for JPEG/WebP. gpt-image-1 only.
        background: Background type (transparent, opaque, auto). gpt-image-1 only.
        response_format: Return format: url (default) or b64_json. gpt-image-1 always returns base64.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return "Error: OPENAI_API_KEY is not set. Set it to use image generation."
    prompt = (prompt or "").strip()
    if not prompt:
        return "Error: prompt cannot be empty."
    try:
        client = AsyncOpenAI(api_key=api_key)
        kwargs: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": 1,
        }
        if _is_gpt_image_model(model):
            kwargs["size"] = size
            if quality is not None:
                kwargs["quality"] = quality
            if output_format is not None:
                kwargs["output_format"] = output_format
            if output_compression is not None:
                kwargs["output_compression"] = output_compression
            if background is not None:
                kwargs["background"] = background
            # gpt-image-1 returns base64 by default; no response_format param
        else:
            kwargs["size"] = size
            kwargs["response_format"] = response_format
            if quality is not None and model == "dall-e-3":
                kwargs["quality"] = quality

        response = await client.images.generate(**kwargs)
        if not response.data or len(response.data) == 0:
            return "Error generating image: no data in response."

        item = response.data[0]
        url = getattr(item, "url", None)
        b64 = getattr(item, "b64_json", None)

        if url:
            return f"Image generated: {url}"
        if b64:
            n_chars = len(b64)
            if response_format == "url" and not _is_gpt_image_model(model):
                return "Error generating image: requested URL but got base64."
            return f"Image generated (base64, {n_chars} characters). Use the tool result to display the image."
        return "Error generating image: no URL or base64 in response."
    except Exception as e:
        logger.warning("Image generation failed: %s", e)
        return f"Error generating image: {e!s}"