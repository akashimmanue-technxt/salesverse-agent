"""Define the onboarding agent's API tools."""

import base64
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
from openai import AsyncOpenAI

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from onboarding_agent.context import Context
from onboarding_agent.prompts import KYC_UPLOAD_SUCCESS_NOTE

logger = logging.getLogger(__name__)

# Canonical enum values for customer-onboarding API (align with backend DTOs).
KYC_TYPES = frozenset({"Passport", "IC"})
KYC_NORMALIZE = {"passport": "Passport", "ic": "IC", "id": "IC"}
CUSTOMER_STATUS_VALUES = frozenset(
    {"InProgress", "PendingPayment", "Active", "Rejected", "UnderReview", "UnderwritingFailed", "Approved"}
)
PREMIUM_FREQUENCIES = frozenset({"Monthly", "Quarterly", "HalfYearly", "Annual"})
PREMIUM_FREQUENCY_NORMALIZE = {
    "monthly": "Monthly",
    "quarterly": "Quarterly",
    "halfyearly": "HalfYearly",
    "annual": "Annual",
    "yearly": "Annual",
}
GENDER_VALUES = frozenset({"male", "female"})
PREVIEW_STATUS_VALUES = frozenset({"Approved", "Rejected", "Pending"})
HEALTH_YES_NO = frozenset({"yes", "no"})


def _normalize_kyc(value: str) -> str | None:
    """Return Passport or IC if value maps to a valid KYC type, else None."""
    if not value:
        return None
    s = value.strip()
    if s in KYC_TYPES:
        return s
    return KYC_NORMALIZE.get(s.lower())


def _normalize_gender(value: str) -> str | None:
    """Return male or female if value maps to a valid gender, else None."""
    if not value:
        return None
    key = value.strip().lower()
    if key in GENDER_VALUES:
        return key
    return None


def _normalize_premium_frequency(value: str) -> str | None:
    """Return one of Monthly, Quarterly, HalfYearly, Annual if value maps, else None."""
    if not value:
        return None
    s = value.strip()
    if s in PREMIUM_FREQUENCIES:
        return s
    key = s.lower().replace(" ", "").replace("-", "")
    return PREMIUM_FREQUENCY_NORMALIZE.get(key)


def _user_facing_error(msg: str, tell_user: str | None = None) -> str:
    """Return a tool error string; optionally include a phrase for the LLM to tell the user."""
    if tell_user:
        return f"Error: {msg} Tell the user: {tell_user}"
    return f"Error: {msg}"


def _sanitize_base64(s: str) -> str:
    """Extract and clean base64 payload for decoding. Handles data URLs, trailing garbage, and missing padding."""
    if ";base64," in s:
        s = s.split(";base64,", 1)[1]
    s = "".join(s.split())  # strip all whitespace including newlines
    # Keep only base64 alphabet to avoid "Excess data after padding"
    s = "".join(c for c in s if c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
    # Ensure padding so length is multiple of 4 (fixes "Incorrect padding" when client sends unpadded base64)
    r = len(s) % 4
    if r == 2:
        s += "=="
    elif r == 3:
        s += "="
    return s


async def _fetch_customer(
    api_base_url: str, customer_id: str, headers: dict[str, str]
) -> tuple[dict | None, str]:
    """GET customer; return (customer_dict, '') or (None, user_facing_error_string)."""
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return (
            None,
            _user_facing_error(
                f"API {e.response.status_code}: {e.response.text}",
                "We couldn't load the application; please try again.",
            ),
        )
    except Exception as e:
        return (
            None,
            _user_facing_error(
                f"Fetch failed: {e!s}",
                "Something went wrong; please try again.",
            ),
        )
    customer = data.get("data", data) if isinstance(data, dict) else {}
    return (customer, "")


def _api_headers(
    api_key: str,
    user_id: str,
    accept_language: str | None = None,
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
    if accept_language and (accept_language := accept_language.strip()):
        headers["Accept-Language"] = accept_language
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
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID.",
            "We couldn't find your application; please start from the beginning or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            return json.dumps(resp.json())
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error {e.response.status_code}: {e.response.text}",
            "Something went wrong loading your details; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Fetching customer failed: {e!s}",
            "Something went wrong; please try again.",
        )


@tool
async def get_customer_products(
    page: int = 1,
    limit: int = 10,
    *,
    runtime: ToolRuntime[Context],
    gender: str | None = None,
    age_range: str | None = None,
    occupation_category: str | None = None,
    priority: str | None = None,
    risk_profile: str | None = None,
) -> str:
    """Fetch available insurance products from the backend API (Find My Plan).

    Use after occupation, priority based on needs, and risk profile have been collected.
    Use get_customer to verify; if any are missing, ask the user first.
    Optional filters personalize results (gender, ageRange, occupationCategory, priority, riskProfile).

    Args:
        page: Page number (default 1).
        limit: Number of items per page (default 10).
        gender: Optional filter; e.g. male, female.
        age_range: Optional filter; e.g. 25-35.
        occupation_category: Optional filter; e.g. Professionals, Business Owners.
        priority: Optional filter; e.g. Protection, Investment.
        risk_profile: Optional filter; e.g. Conservative, Moderate, Aggressive.
    """
    ctx = runtime.context
    api_base_url = ctx.api_base_url
    api_key = ctx.api_key
    user_id = ctx.user_id
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    q: dict[str, str | int] = {"page": page, "limit": limit}
    if gender is not None and str(gender).strip():
        q["gender"] = str(gender).strip()
    if age_range is not None and str(age_range).strip():
        q["ageRange"] = str(age_range).strip()
    if occupation_category is not None and str(occupation_category).strip():
        q["occupationCategory"] = str(occupation_category).strip()
    if priority is not None and str(priority).strip():
        q["priority"] = str(priority).strip()
    if risk_profile is not None and str(risk_profile).strip():
        q["riskProfile"] = str(risk_profile).strip()
    url = f"{api_base_url.rstrip('/')}/customer-products?{urlencode(q)}"
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            result = json.dumps(resp.json())
            logger.info("Customer products: %s", result)
            return result
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error {e.response.status_code}: {e.response.text}",
            "Something went wrong loading plans; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Fetching customer products failed: {e!s}",
            "Something went wrong; please try again.",
        )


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
    age: int | None = None,
    kyc_id_proof: str | None = None,
    nationality: str | None = None,
    currency: str = "VND",
    smoking_status: str = "no",
    diagnosed_conditions_diabetes: str = "no",
    recent_abnormal_medical_test: str = "no",
    recent_symptoms_in_last_6_month: str = "no",
    family_heart_history_stroke: str = "no",
    pre_existing_conditions: str = "no",
    major_surgery_history: str = "no",
    has_existing_policy: str = "no",
) -> str:
    """Create a new customer in the backend API (Step 1).

    Required: fullName, emailId, mobileNumber, dob, isProposerSameAsLifeInsured,
    kycAuthenticationCKYC (Passport or IC). Optional: gender, kycIdNumber, nationality, etc.
    Do not wait for the KYC document image or kycIdNumber; create the customer first,
    then request the document upload and use upload_kyc_document.
    Step 1 completion (per UI) also requires gender, kycIdNumber, and KYC document upload
    after creation; collect these before suggesting the user move to Step 2.

    Args:
        full_name: Customer's full name.
        email_id: Customer's email address.
        mobile_number: Customer's mobile number (e.g. +91 88382 60060 or 918838260060); spaces are allowed and will be normalized.
        dob: Date of birth in YYYY-MM-DD format (e.g. 1998-01-12).
        is_proposer_same_as_life_insured: True if proposer and life insured are the same.
        kyc_authentication_ckyc: KYC document type: Passport or IC (only these values).
        gender: Optional; male or female (API accepts only these).
        kyc_id_number: Optional; ID number from KYC document.
        age: Optional; age in years (can be derived from dob).
        kyc_id_proof: Optional; URL of uploaded KYC document.
        nationality: Optional; e.g. Malaysian, Vietnamese.
        currency: Currency code (default VND).
        smoking_status: Default no.
        diagnosed_conditions_diabetes: Default no.
        recent_abnormal_medical_test: Default no.
        recent_symptoms_in_last_6_month: Default no.
        family_heart_history_stroke: Default no.
        pre_existing_conditions: Default no.
        major_surgery_history: Default no.
        has_existing_policy: Default no.
    """
    ctx = runtime.context
    api_base_url = ctx.api_base_url
    api_key = ctx.api_key
    user_id = ctx.user_id
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    full_name = (full_name or "").strip()
    if not full_name:
        return _user_facing_error(
            "full_name is required and cannot be empty.",
            "Please provide your full name so we can create your application.",
        )
    email_id = (email_id or "").strip()
    if not email_id:
        return _user_facing_error(
            "email_id is required and cannot be empty.",
            "Please provide your email address so we can create your application.",
        )
    dob = (dob or "").strip()
    if not dob:
        return _user_facing_error(
            "dob is required and cannot be empty.",
            "Please provide your date of birth (YYYY-MM-DD) so we can create your application.",
        )
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", dob):
        return _user_facing_error(
            "dob must be in YYYY-MM-DD format.",
            "Please provide your date of birth in YYYY-MM-DD format (e.g. 1998-01-12).",
        )
    kyc_normalized = _normalize_kyc(kyc_authentication_ckyc)
    if kyc_normalized is None:
        return _user_facing_error(
            "kyc_authentication_ckyc must be Passport or IC.",
            "Please specify KYC document type: Passport or IC.",
        )
    kyc_authentication_ckyc = kyc_normalized
    if gender is not None:
        gender_normalized = _normalize_gender(gender)
        if gender_normalized is None:
            return _user_facing_error(
                "gender must be male or female.",
                "Please specify gender as male or female.",
            )
        gender = gender_normalized
    mobile_number = (mobile_number or "").replace(" ", "").strip()
    if not mobile_number:
        return _user_facing_error(
            "mobile_number is required and cannot be empty.",
            "Please provide a valid mobile number so we can create your application.",
        )
    url = f"{api_base_url.rstrip('/')}/customers"
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    body: dict[str, Any] = {
        "fullName": full_name,
        "emailId": email_id,
        "mobileNumber": mobile_number,
        "dob": dob,
        "isProposerSameAsLifeInsured": is_proposer_same_as_life_insured,
        "kycAuthenticationCKYC": kyc_authentication_ckyc,
        "currency": currency or "VND",
        "smokingStatus": smoking_status or "no",
        "diagnosed_conditions_diabetes": diagnosed_conditions_diabetes or "no",
        "recent_abnormal_medical_test": recent_abnormal_medical_test or "no",
        "recent_symptoms_in_last_6Month": recent_symptoms_in_last_6_month or "no",
        "family_heart_history_stroke": family_heart_history_stroke or "no",
        "pre_existing_conditions": pre_existing_conditions or "no",
        "major_surgery_history": major_surgery_history or "no",
        "hasExistingPolicy": has_existing_policy or "no",
        "status": "InProgress",
        "reasonForRejection": "",
        "paymentCompleted": False,
        "paymentDate": "",
        "paymentLinkEmailSent": False,
        "paymentLinkSentDate": "",
    }
    if gender is not None:
        body["gender"] = gender
    if kyc_id_number is not None:
        body["kycIdNumber"] = kyc_id_number
    if age is not None:
        body["age"] = age
    if kyc_id_proof is not None:
        body["kycIdProof"] = kyc_id_proof
    if nationality is not None:
        body["nationality"] = nationality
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
        return _user_facing_error(
            f"API error {e.response.status_code}: {e.response.text}",
            "We couldn't save your details right now; please check the information and try again.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Creating customer failed: {e!s}",
            "Something went wrong; please try again.",
        )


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
    residential_address: str | None = None,
    payment_frequency: str | None = None,
    product_with_plan: str | None = None,
    policy_term: int | None = None,
    premium_paying_terms_in_year: int | None = None,
    premium_frequency: str | None = None,
    premium: float | int | None = None,
    sum_insured: str | None = None,
    currency: str | None = None,
    title: str | None = None,
    fathers_name: str | None = None,
    place_of_birth: str | None = None,
    marital_status: str | None = None,
    educational_qualification: str | None = None,
    residential_status: str | None = None,
    age_proof: str | None = None,
    id_proof: str | None = None,
    bank_statement: str | None = None,
    address_proof: str | None = None,
    bank_name: str | None = None,
    bank_number: str | None = None,
    ifsc_code: str | None = None,
    other_bank_details: str | None = None,
    height: str | None = None,
    weight: str | None = None,
    smoking_status: str | None = None,
    smoking_count: str | None = None,
    diagnosed_conditions_diabetes: str | None = None,
    recent_abnormal_medical_test: str | None = None,
    recent_symptoms_in_last_6_month: str | None = None,
    family_heart_history_stroke: str | None = None,
    pre_existing_conditions: str | None = None,
    major_surgery_history: str | None = None,
    recent_symptoms_in_last_6_month_details: str | None = None,
    family_heart_history_stroke_details: str | None = None,
    pre_existing_conditions_details: str | None = None,
    major_surgery_history_details: str | None = None,
    has_existing_policy: str | None = None,
    policy_number: str | None = None,
    sum_assured: str | None = None,
    name_of_insurer: str | None = None,
    year_of_issue: str | None = None,
    existing_policy_proof: str | None = None,
    nominees: str | None = None,
    accepted_terms_and_conditions: bool | None = None,
    e_signature: str | None = None,
    e_signature_date: str | None = None,
    preview_status: str | None = None,
    preview_reason_for_rejection: str | None = None,
    status: str | None = None,
    payment_completed: bool | None = None,
    payment_date: str | None = None,
    payment_link_email_sent: bool | None = None,
    payment_link_sent_date: str | None = None,
    is_preview_sent: bool | None = None,
    preview_sent_date: str | None = None,
    submission_date: str | None = None,
    reason_for_rejection: str | None = None,
) -> str:
    """Update an existing customer in the backend API.

    Step 2: save needs analysis (occupation, priorityBasedOnNeeds, riskProfile, productWithPlan).
    Step 3: save benefit illustration (policyTerm, premiumPayingTermsInYear, premiumFrequency, premium, sumInsured, currency, productWithPlan, kycIdProof).
    Step 4: save full proposal (personal, residentialAddress, documents, health, nominees). For full address use residential_address (JSON: address, country, state, city, pincode, landmark, telephone, annualIncome, uanNumber); input postalCode is mapped to pincode for the API. Partial params are for overrides. height/weight are sent as strings (backend String, maxlength 10). smoking_count is sent as number when smoking_status is yes. Nominees: backend expects name, dob, gender, relationship, percentage; id is optional. existingPolicyProof is optional and may not be in all API specs.
    Step 5: save declaration (acceptedTermsAndConditions, eSignature, eSignatureDate). If previewStatus is Rejected, do not call until status changes.
    Step 6: status, paymentCompleted, paymentDate, paymentLinkEmailSent, paymentLinkSentDate, isPreviewSent, previewSentDate.
    Customer ID comes from config. Send only the fields you have collected (partial updates supported).

    Args:
        full_name: Customer's full name.
        email_id: Customer's email address.
        mobile_number: Customer's mobile number.
        occupation: Occupation category (Step 2).
        priority_based_on_needs: e.g. Protection, Investment (Step 2).
        risk_profile: e.g. Conservative, Moderate, Aggressive (Step 2).
        product_with_plan: JSON string of productWithPlan object (Step 2/3).
        policy_term: Policy term in years (Step 3).
        premium_paying_terms_in_year: Premium paying term in years (Step 3).
        premium_frequency: One of Monthly, Quarterly, HalfYearly, Annual (Step 3).
        premium: Premium amount (Step 3).
        sum_insured: Sum insured (Step 3).
        currency: Currency code (Step 3).
        title: Personal title (Step 4).
        fathers_name: Father's name (Step 4).
        place_of_birth: Place of birth (Step 4).
        marital_status: Marital status (Step 4).
        educational_qualification: Education (Step 4).
        residential_status: Residential status (Step 4).
        residential_address: JSON string for full address object: address, country, state, city, pincode (or postalCode; mapped to pincode), landmark, telephone, annualIncome, uanNumber (Step 4).
        age_proof: Age proof document URL (Step 4).
        id_proof: ID proof URL (Step 4).
        bank_statement: Bank statement URL (Step 4).
        address_proof: Address proof URL (Step 4).
        bank_name: Bank name (Step 4, optional).
        bank_number: Bank account number (Step 4, optional).
        ifsc_code: IFSC code (Step 4, optional).
        other_bank_details: Other bank details (Step 4, optional).
        height: Height (Step 4); sent as string (backend String, maxlength 10).
        weight: Weight (Step 4); sent as string (backend String, maxlength 10).
        smoking_status: yes or no (Step 4).
        smoking_count: Optional; when smoking_status is yes; sent as number (Step 4).
        diagnosed_conditions_diabetes: yes or no (Step 4).
        recent_abnormal_medical_test: yes or no (Step 4).
        recent_symptoms_in_last_6_month: yes or no (Step 4).
        family_heart_history_stroke: yes or no (Step 4).
        pre_existing_conditions: yes or no (Step 4).
        major_surgery_history: yes or no (Step 4).
        recent_symptoms_in_last_6_month_details: Optional JSON object when recent_symptoms_in_last_6_month is yes; keys: disease, duration, complaintsAndDiagnosis, treatment, phsycisianNameAndHospital, uploadReportsOrSupportingDocuments (Step 4).
        family_heart_history_stroke_details: Optional JSON object when family_heart_history_stroke is yes; same keys as above (Step 4).
        pre_existing_conditions_details: Optional JSON object when pre_existing_conditions is yes; same keys as above (Step 4).
        major_surgery_history_details: Optional JSON object when major_surgery_history is yes; same keys as above (Step 4).
        has_existing_policy: yes or no (Step 4).
        policy_number: Existing policy number if hasExistingPolicy (Step 4).
        sum_assured: Existing sum assured (Step 4).
        name_of_insurer: Existing insurer name (Step 4).
        year_of_issue: Year of issue (Step 4).
        existing_policy_proof: Existing policy proof URL (Step 4).
        nominees: JSON string array of {name, dob, gender, relationship, percentage}; gender must be male or female per nominee; id optional (Step 4).
        accepted_terms_and_conditions: True when customer accepts terms (Step 5).
        e_signature: URL of uploaded signature image (Step 5).
        e_signature_date: ISO date of signature (Step 5).
        preview_status: One of Approved, Rejected, Pending (Step 5).
        preview_reason_for_rejection: Reason if preview rejected (Step 5).
        status: One of InProgress, UnderReview, Approved, PendingPayment, Active, Rejected, UnderwritingFailed (Step 6).
        payment_completed: True when payment done (Step 6).
        payment_date: ISO date of payment (Step 6).
        payment_link_email_sent: True when payment link email sent (Step 6).
        payment_link_sent_date: ISO date (Step 6).
        is_preview_sent: True when preview email sent (Step 4).
        preview_sent_date: ISO date when preview sent (Step 4).
        submission_date: ISO date of application submission (optional).
        reason_for_rejection: Reason for rejection if applicable (optional).
    """
    ctx = runtime.context
    api_base_url = ctx.api_base_url
    api_key = ctx.api_key
    user_id = ctx.user_id
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID to update a customer.",
            "We couldn't find your application; please start from the beginning or contact support.",
        )
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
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
        gender_normalized = _normalize_gender(gender)
        if gender_normalized is None:
            return _user_facing_error(
                "gender must be male or female.",
                "Please specify gender as male or female.",
            )
        body["gender"] = gender_normalized
    if kyc_authentication_ckyc is not None:
        kyc_normalized = _normalize_kyc(kyc_authentication_ckyc)
        if kyc_normalized is None:
            return _user_facing_error(
                "kyc_authentication_ckyc must be Passport or IC.",
                "Please specify KYC document type: Passport or IC.",
            )
        body["kycAuthenticationCKYC"] = kyc_normalized
    if kyc_id_number is not None:
        body["kycIdNumber"] = kyc_id_number
    if kyc_id_proof is not None:
        body["kycIdProof"] = kyc_id_proof
    if nationality is not None:
        body["nationality"] = nationality
    if residential_address is not None:
        residential_address = residential_address.strip()
        if residential_address:
            try:
                body["residentialAddress"] = json.loads(residential_address)
                addr = body["residentialAddress"]
                if isinstance(addr, dict) and "postalCode" in addr:
                    addr["pincode"] = addr.pop("postalCode")
            except json.JSONDecodeError as e:
                return _user_facing_error(
                    f"residential_address must be valid JSON. {e!s}",
                    "There was a problem with the address details; please try again.",
                )
    if (
        residential_address_state is not None
        or residential_address_city is not None
        or residential_address_telephone is not None
    ):
        if "residentialAddress" not in body:
            body["residentialAddress"] = {}
        if residential_address_state is not None:
            body["residentialAddress"]["state"] = residential_address_state
        if residential_address_city is not None:
            body["residentialAddress"]["city"] = residential_address_city
        if residential_address_telephone is not None:
            body["residentialAddress"]["telephone"] = residential_address_telephone
    if payment_frequency is not None:
        pf = _normalize_premium_frequency(payment_frequency)
        if pf is None:
            return _user_facing_error(
                "payment_frequency must be one of: Monthly, Quarterly, HalfYearly, Annual.",
                "Please choose payment frequency: Monthly, Quarterly, HalfYearly, or Annual.",
            )
        body["paymentFrequency"] = pf
    if product_with_plan is not None:
        product_with_plan = product_with_plan.strip()
        if not product_with_plan:
            return _user_facing_error(
                "product_with_plan cannot be empty when provided.",
                "Please select a plan to continue.",
            )
        try:
            body["productWithPlan"] = json.loads(product_with_plan)
        except json.JSONDecodeError as e:
            return _user_facing_error(
                f"product_with_plan must be valid JSON. {e!s}",
                "There was a problem with the plan data; please try selecting again.",
            )
    if policy_term is not None:
        body["policyTerm"] = policy_term
    if premium_paying_terms_in_year is not None:
        body["premiumPayingTermsInYear"] = premium_paying_terms_in_year
    if premium_frequency is not None:
        pf = _normalize_premium_frequency(premium_frequency)
        if pf is None:
            return _user_facing_error(
                "premium_frequency must be one of: Monthly, Quarterly, HalfYearly, Annual.",
                "Please choose premium frequency: Monthly, Quarterly, HalfYearly, or Annual.",
            )
        body["premiumFrequency"] = pf
    if premium is not None:
        body["premium"] = premium
    if sum_insured is not None:
        body["sumInsured"] = sum_insured
    if currency is not None:
        body["currency"] = currency
    if title is not None:
        body["title"] = title
    if fathers_name is not None:
        body["fathersName"] = fathers_name
    if place_of_birth is not None:
        body["placeOfBirth"] = place_of_birth
    if marital_status is not None:
        body["maritalStatus"] = marital_status
    if educational_qualification is not None:
        body["educationalQualification"] = educational_qualification
    if residential_status is not None:
        body["residentialStatus"] = residential_status
    if age_proof is not None:
        body["ageProof"] = age_proof
    if id_proof is not None:
        body["idProof"] = id_proof
    if bank_statement is not None:
        body["bankStatement"] = bank_statement
    if address_proof is not None:
        body["addressProof"] = address_proof
    if bank_name is not None:
        body["bankName"] = bank_name
    if bank_number is not None:
        body["bankNumber"] = bank_number
    if ifsc_code is not None:
        body["IFSCcode"] = ifsc_code
    if other_bank_details is not None:
        body["otherBankDetails"] = other_bank_details
    if height is not None:
        s = str(height).strip()[:10]
        body["height"] = s
    if weight is not None:
        s = str(weight).strip()[:10]
        body["weight"] = s
    if smoking_status is not None:
        body["smokingStatus"] = smoking_status
    if smoking_count is not None:
        try:
            s = str(smoking_count).strip()
            body["smokingCount"] = int(s) if s.isdigit() else float(s)
        except (ValueError, TypeError):
            return _user_facing_error(
                "smoking_count must be a valid number.",
                "Please provide smoking count as a number.",
            )
    if diagnosed_conditions_diabetes is not None:
        body["diagnosed_conditions_diabetes"] = diagnosed_conditions_diabetes
    if recent_abnormal_medical_test is not None:
        body["recent_abnormal_medical_test"] = recent_abnormal_medical_test
    if recent_symptoms_in_last_6_month is not None:
        body["recent_symptoms_in_last_6Month"] = recent_symptoms_in_last_6_month
    if family_heart_history_stroke is not None:
        body["family_heart_history_stroke"] = family_heart_history_stroke
    if pre_existing_conditions is not None:
        body["pre_existing_conditions"] = pre_existing_conditions
    if major_surgery_history is not None:
        body["major_surgery_history"] = major_surgery_history
    for details_param, body_key in [
        (recent_symptoms_in_last_6_month_details, "recent_symptoms_in_last_6Month_details"),
        (family_heart_history_stroke_details, "family_heart_history_stroke_details"),
        (pre_existing_conditions_details, "pre_existing_conditions_details"),
        (major_surgery_history_details, "major_surgery_history_details"),
    ]:
        if details_param is not None and details_param.strip():
            try:
                parsed = json.loads(details_param)
                if not isinstance(parsed, dict):
                    return _user_facing_error(
                        f"{body_key} must be a JSON object.",
                        "Please provide the health details as a valid JSON object.",
                    )
                body[body_key] = parsed
            except json.JSONDecodeError as e:
                return _user_facing_error(
                    f"{body_key} must be valid JSON. {e!s}",
                    "Please check the health details format and try again.",
                )
    if has_existing_policy is not None:
        body["hasExistingPolicy"] = has_existing_policy
    if policy_number is not None:
        body["policyNumber"] = policy_number
    if sum_assured is not None:
        body["sumAssured"] = sum_assured
    if name_of_insurer is not None:
        body["nameOfInsurer"] = name_of_insurer
    if year_of_issue is not None:
        body["yearOfIssue"] = year_of_issue
    if existing_policy_proof is not None:
        body["existingPolicyProof"] = existing_policy_proof
    if nominees is not None:
        nominees = nominees.strip()
        if not nominees:
            return _user_facing_error(
                "nominees cannot be empty when provided.",
                "Please provide at least one nominee.",
            )
        try:
            parsed_nominees = json.loads(nominees)
            if not isinstance(parsed_nominees, list):
                return _user_facing_error(
                    "nominees must be a JSON array.",
                    "Please provide nominees as a list of objects with name, dob, gender, relationship, percentage.",
                )
            for i, nom in enumerate(parsed_nominees):
                if not isinstance(nom, dict):
                    return _user_facing_error(
                        f"nominees[{i}] must be an object.",
                        "Each nominee must be an object with name, dob, gender, relationship, percentage.",
                    )
                g = nom.get("gender")
                if g is not None and str(g).strip():
                    g_norm = _normalize_gender(str(g))
                    if g_norm is None:
                        return _user_facing_error(
                            f"nominees[{i}].gender must be male or female (got {g!r}).",
                            "Each nominee's gender must be male or female.",
                        )
                    nom["gender"] = g_norm
            body["nominees"] = parsed_nominees
        except json.JSONDecodeError as e:
            return _user_facing_error(
                f"nominees must be valid JSON array. {e!s}",
                "There was a problem with the nominee details; please check the format and try again.",
            )
    if accepted_terms_and_conditions is not None:
        body["acceptedTermsAndConditions"] = accepted_terms_and_conditions
    if e_signature is not None:
        body["eSignature"] = e_signature
    if e_signature_date is not None:
        body["eSignatureDate"] = e_signature_date
    if preview_status is not None:
        ps = preview_status.strip()
        if ps not in PREVIEW_STATUS_VALUES:
            return _user_facing_error(
                "preview_status must be one of: Approved, Rejected, Pending.",
                "Please use a valid preview status.",
            )
        body["previewStatus"] = ps
    if preview_reason_for_rejection is not None:
        body["previewReasonForRejection"] = preview_reason_for_rejection
    if status is not None:
        st = status.strip()
        if st not in CUSTOMER_STATUS_VALUES:
            return _user_facing_error(
                "status must be one of: InProgress, PendingPayment, Active, Rejected, UnderReview, UnderwritingFailed, Approved.",
                "Please use a valid customer status.",
            )
        body["status"] = st
    if payment_completed is not None:
        body["paymentCompleted"] = payment_completed
    if payment_date is not None:
        body["paymentDate"] = payment_date
    if payment_link_email_sent is not None:
        body["paymentLinkEmailSent"] = payment_link_email_sent
    if payment_link_sent_date is not None:
        body["paymentLinkSentDate"] = payment_link_sent_date
    if is_preview_sent is not None:
        body["isPreviewSent"] = is_preview_sent
    if preview_sent_date is not None:
        body["previewSentDate"] = preview_sent_date
    if submission_date is not None:
        body["submissionDate"] = submission_date
    if reason_for_rejection is not None:
        body["reasonForRejection"] = reason_for_rejection
    if not body:
        return _user_facing_error(
            "Provide at least one field to update.",
            "Please provide the information you want to update.",
        )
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
        return _user_facing_error(
            f"API error {e.response.status_code}: {e.response.text}",
            "We couldn't save your updates right now; please try again.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Updating customer failed: {e!s}",
            "Something went wrong; please try again.",
        )


def _mime_type_from_filename(filename: str) -> str:
    """Infer MIME type from filename extension. Default image/jpeg."""
    if not filename:
        return "image/jpeg"
    lower = filename.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".jpg") or lower.endswith(".jpeg"):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".gif"):
        return "image/gif"
    return "image/jpeg"


def _upload_headers(api_key: str, user_id: str) -> dict[str, str]:
    """Headers for file upload (no Content-Type; httpx sets multipart boundary)."""
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if user_id:
        headers["currentuser"] = json.dumps({"id": user_id})
    return headers


async def upload_kyc_file(
    api_base_url: str,
    api_key: str,
    user_id: str,
    customer_id: str,
    file_content_base64: str,
    filename: str,
    kyc_id_number: str | None = None,
    accept_language: str = "",
) -> str:
    """Upload a KYC file to the backend and update the customer with the document URL.

    Used by the upload_kyc_document tool.
    Returns a success message string or an error message starting with "Error:".
    """
    filename = (filename or "document.jpg").strip()
    try:
        content_bytes = base64.b64decode(_sanitize_base64(file_content_base64), validate=True)
    except Exception as e:
        return _user_facing_error(
            f"invalid base64 file content: {e!s}",
            "The document could not be read; please try uploading again or use another format.",
        )
    mime_type = _mime_type_from_filename(filename)
    upload_url = f"{api_base_url.rstrip('/')}/file-upload/single/file"
    upload_headers = _upload_headers(api_key, user_id)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                upload_url,
                headers=upload_headers,
                files={"file": (filename, content_bytes, mime_type)},
                data={"folder": "customer-onboarding", "fileType": "image"},
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error uploading file: {e.response.status_code}: {e.response.text}",
            "We couldn't upload the document right now; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Uploading file failed: {e!s}",
            "Something went wrong uploading your document; please try again.",
        )
    if not data.get("success") or not isinstance(data.get("data"), dict):
        return _user_facing_error(
            "upload response missing success or data.",
            "We couldn't process the upload; please try again.",
        )
    file_url = data["data"].get("fileUrl")
    if not file_url:
        return _user_facing_error(
            "upload response missing data.fileUrl.",
            "We couldn't process the upload; please try again.",
        )
    put_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    put_headers = _api_headers(api_key, user_id, accept_language or None)
    body: dict[str, Any] = {"kycIdProof": file_url}
    if kyc_id_number is not None and (kyc_id_number or "").strip():
        body["kycIdNumber"] = kyc_id_number.strip()
    try:
        async with httpx.AsyncClient() as client:
            put_resp = await client.put(
                put_url, headers=put_headers, json=body, timeout=30.0
            )
            put_resp.raise_for_status()
            logger.info("KYC document uploaded and customer updated: %s", file_url)
    except httpx.HTTPStatusError as e:
        return f"File uploaded but API error updating customer: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"File uploaded but error updating customer: {e!s}"
    msg = KYC_UPLOAD_SUCCESS_NOTE
    if body.get("kycIdNumber"):
        msg += f" IC/passport number saved: {body['kycIdNumber']}."
    return msg


# Step 4 proposal document field names (document_type -> API body key)
_PROPOSAL_DOCUMENT_FIELD: dict[str, str] = {
    "id_proof": "idProof",
    "bank_statement": "bankStatement",
    "address_proof": "addressProof",
}


async def upload_proposal_document_file(
    api_base_url: str,
    api_key: str,
    user_id: str,
    customer_id: str,
    file_content_base64: str,
    filename: str,
    document_type: str,
    accept_language: str = "",
) -> str:
    """Upload a Step 4 proposal document (id proof, bank statement, or address proof) and update the customer with the URL.

    Used by the upload_proposal_document tool.
    document_type must be one of: id_proof, bank_statement, address_proof.
    """
    field_key = _PROPOSAL_DOCUMENT_FIELD.get(document_type)
    if not field_key:
        return _user_facing_error(
            f"document_type must be one of: id_proof, bank_statement, address_proof; got {document_type!r}.",
            "We couldn't identify the document type; please specify ID proof, bank statement, or address proof.",
        )
    filename = (filename or "document.jpg").strip()
    try:
        content_bytes = base64.b64decode(_sanitize_base64(file_content_base64), validate=True)
    except Exception as e:
        return _user_facing_error(
            f"invalid base64 file content: {e!s}",
            "The document could not be read; please try uploading again or use another format.",
        )
    mime_type = _mime_type_from_filename(filename)
    upload_url = f"{api_base_url.rstrip('/')}/file-upload/single/file"
    upload_headers = _upload_headers(api_key, user_id)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                upload_url,
                headers=upload_headers,
                files={"file": (filename, content_bytes, mime_type)},
                data={"folder": "customer-onboarding", "fileType": "image"},
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error uploading file: {e.response.status_code}: {e.response.text}",
            "We couldn't upload the document right now; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Uploading file failed: {e!s}",
            "Something went wrong uploading your document; please try again.",
        )
    if not data.get("success") or not isinstance(data.get("data"), dict):
        return _user_facing_error(
            "upload response missing success or data.",
            "We couldn't process the upload; please try again.",
        )
    file_url = data["data"].get("fileUrl")
    if not file_url:
        return _user_facing_error(
            "upload response missing data.fileUrl.",
            "We couldn't process the upload; please try again.",
        )
    put_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    put_headers = _api_headers(api_key, user_id, accept_language or None)
    body: dict[str, Any] = {field_key: file_url}
    try:
        async with httpx.AsyncClient() as client:
            put_resp = await client.put(
                put_url, headers=put_headers, json=body, timeout=30.0
            )
            put_resp.raise_for_status()
            logger.info("Proposal document (%s) uploaded and customer updated: %s", document_type, file_url)
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"File uploaded but API error updating customer: {e.response.status_code}: {e.response.text}",
            "The document was uploaded but we couldn't save it; please try again.",
        )
    except Exception as e:
        return _user_facing_error(
            f"File uploaded but error updating customer: {e!s}",
            "The document was uploaded but something went wrong; please try again.",
        )
    label = {"id_proof": "ID proof", "bank_statement": "Bank statement", "address_proof": "Address proof"}.get(document_type, document_type)
    return f"{label} uploaded and customer updated with {field_key}."


@tool
async def upload_kyc_document(
    file_path: str,
    filename: str | None = None,
    kyc_id_number: str | None = None,
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Upload a KYC document (Passport or IC image) and update the customer with the document URL and optional ID number.

    Use only after a customer has been created (create_customer). Use when the user provides or uploads a Passport or IC image. Uploads the file to the backend,
    then updates the current customer with kycIdProof (file URL) and optionally kycIdNumber.
    The customer ID comes from config; do not ask the user for it.
    Use the file_path provided in the system message when the user has attached an image.

    Args:
        file_path: Path to the image file (e.g. the path provided in the system message for the user's attachment).
        filename: Optional; original filename for multipart and MIME type. Defaults to the basename of file_path.
        kyc_id_number: Optional IC or passport number to save with the customer.
    """
    if not os.path.isfile(file_path):
        return _user_facing_error(
            f"file_path does not exist or is not a file: {file_path!r}",
            "We couldn't find the document; please attach your Passport or IC image again.",
        )
    filename = (filename or os.path.basename(file_path)).strip() or "document.jpg"
    try:
        content_bytes = open(file_path, "rb").read()
    except OSError as e:
        return _user_facing_error(
            f"could not read file at {file_path!r}: {e!s}",
            "We couldn't read the document; please try attaching it again.",
        )
    file_content_base64 = base64.b64encode(content_bytes).decode("ascii")
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID to upload a KYC document.",
            "We need to create your application first; please provide your details so we can do that, then you can upload your document.",
        )
    return await upload_kyc_file(
        api_base_url,
        api_key,
        user_id,
        customer_id,
        file_content_base64,
        filename,
        kyc_id_number,
        getattr(ctx, "accept_language", "") or "",
    )


@tool
async def upload_proposal_document(
    file_path: str,
    document_type: str,
    filename: str | None = None,
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Upload a Step 4 proposal document (ID proof, bank statement, or address proof) and update the customer with the document URL.

    Use when the user attaches an image that is clearly an ID proof (additional to KYC), bank statement, or address proof document in Step 4 (Application details).
    Use the file_path provided in the system message when the user has attached an image.
    Customer ID comes from config. Document type must be exactly one of: id_proof, bank_statement, address_proof.

    Args:
        file_path: Path to the image file (e.g. the path provided in the system message for the user's attachment).
        document_type: One of: id_proof (maps to idProof), bank_statement (maps to bankStatement), address_proof (maps to addressProof).
        filename: Optional; original filename for upload. Defaults to the basename of file_path.
    """
    if not os.path.isfile(file_path):
        return _user_facing_error(
            f"file_path does not exist or is not a file: {file_path!r}",
            "We couldn't find the document; please attach it again.",
        )
    filename = (filename or os.path.basename(file_path)).strip() or "document.jpg"
    try:
        content_bytes = open(file_path, "rb").read()
    except OSError as e:
        return _user_facing_error(
            f"could not read file at {file_path!r}: {e!s}",
            "We couldn't read the document; please try attaching it again.",
        )
    file_content_base64 = base64.b64encode(content_bytes).decode("ascii")
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID to upload a proposal document.",
            "We need to create your application first; please complete the earlier steps, then you can upload your document.",
        )
    doc_type = document_type.strip().lower().replace(" ", "_")
    return await upload_proposal_document_file(
        api_base_url,
        api_key,
        user_id,
        customer_id,
        file_content_base64,
        filename,
        doc_type,
        getattr(ctx, "accept_language", "") or "",
    )


@tool
async def send_preview_email(
    profile_url: str | None = None,
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Send policy preview email to the customer (Step 4 optional).

    Call when the user asks to send or email the policy preview. Requires customer_id.
    Fetches customer details, sends POST to preview endpoint, then updates customer
    with isPreviewSent and previewSentDate. Use app_origin from context to build
    profileUrl if profile_url not provided.

    Args:
        profile_url: Optional; full URL to policy preview page. If omitted, built from app_origin and customerId.
    """
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    app_origin = (getattr(ctx, "app_origin", None) or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID to send preview email.",
            "We couldn't find your application; please complete the earlier steps first.",
        )
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    get_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(get_url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error fetching customer: {e.response.status_code}: {e.response.text}",
            "We couldn't load your details to send the preview; please try again.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Fetching customer failed: {e!s}",
            "Something went wrong; please try again.",
        )
    if isinstance(data, dict) and "data" in data:
        customer = data["data"]
    else:
        customer = data if isinstance(data, dict) else {}
    customer_name = customer.get("fullName") or "Customer"
    email = customer.get("emailId") or customer.get("email") or ""
    mobile = customer.get("mobileNumber") or customer.get("mobileNumber") or ""
    if not profile_url or not profile_url.strip():
        if not app_origin:
            return _user_facing_error(
                "app_origin (APP_ORIGIN) is not set; required to build profile URL for preview.",
                "We can't send the preview link right now; please try again later or contact support.",
            )
        profile_url = f"{app_origin.rstrip('/')}/customer/policy/{customer_id}/preview"
    else:
        profile_url = profile_url.strip()
    preview_body: dict[str, Any] = {
        "customerId": customer_id,
        "customerName": customer_name,
        "email": email,
        "mobileNumber": mobile,
        "profileUrl": profile_url,
    }
    preview_url = f"{api_base_url.rstrip('/')}/customers/preview"
    try:
        async with httpx.AsyncClient() as client:
            preview_resp = await client.post(
                preview_url, headers=headers, json=preview_body, timeout=30.0
            )
            preview_resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error sending preview email: {e.response.status_code}: {e.response.text}",
            "We couldn't send the preview email right now; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Sending preview email failed: {e!s}",
            "Something went wrong; please try again.",
        )
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    put_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    put_body = {"isPreviewSent": True, "previewSentDate": now_iso}
    try:
        async with httpx.AsyncClient() as client:
            put_resp = await client.put(
                put_url, headers=headers, json=put_body, timeout=30.0
            )
            put_resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"Preview email sent but API error updating customer: {e.response.status_code}: {e.response.text}",
            "The preview email was sent but we couldn't update your record; please try again or contact support.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Preview email sent but error updating customer: {e!s}",
            "The preview email was sent but something went wrong; please try again.",
        )
    return "Policy preview email sent to the customer and customer record updated with isPreviewSent and previewSentDate."


async def _upload_signature_file(
    api_base_url: str,
    api_key: str,
    user_id: str,
    customer_id: str,
    file_content_base64: str,
    filename: str,
    accept_language: str = "",
) -> str:
    """Upload signature image and update customer with eSignature, eSignatureDate, acceptedTermsAndConditions."""
    filename = (filename or "signature.png").strip()
    try:
        content_bytes = base64.b64decode(_sanitize_base64(file_content_base64), validate=True)
    except Exception as e:
        return _user_facing_error(
            f"invalid base64 file content: {e!s}",
            "The signature image could not be read; please try uploading again.",
        )
    mime_type = _mime_type_from_filename(filename)
    upload_url = f"{api_base_url.rstrip('/')}/file-upload/single/file"
    upload_headers = _upload_headers(api_key, user_id)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                upload_url,
                headers=upload_headers,
                files={"file": (filename, content_bytes, mime_type)},
                data={"folder": "customer-signatures", "fileType": "image"},
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error uploading file: {e.response.status_code}: {e.response.text}",
            "We couldn't upload the signature right now; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Uploading file failed: {e!s}",
            "Something went wrong uploading your signature; please try again.",
        )
    if not data.get("success") or not isinstance(data.get("data"), dict):
        return _user_facing_error(
            "upload response missing success or data.",
            "We couldn't process the signature upload; please try again.",
        )
    file_url = data["data"].get("fileUrl")
    if not file_url:
        return _user_facing_error(
            "upload response missing data.fileUrl.",
            "We couldn't process the signature upload; please try again.",
        )
    put_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    put_headers = _api_headers(api_key, user_id, accept_language or "")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    body: dict[str, Any] = {
        "eSignature": file_url,
        "eSignatureDate": now_iso,
        "acceptedTermsAndConditions": True,
    }
    try:
        async with httpx.AsyncClient() as client:
            put_resp = await client.put(
                put_url, headers=put_headers, json=body, timeout=30.0
            )
            put_resp.raise_for_status()
            logger.info("Signature uploaded and customer updated: %s", file_url)
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"File uploaded but API error updating customer: {e.response.status_code}: {e.response.text}",
            "Your signature was uploaded but we couldn't save it; please try again.",
        )
    except Exception as e:
        return _user_facing_error(
            f"File uploaded but error updating customer: {e!s}",
            "Your signature was uploaded but something went wrong; please try again.",
        )
    return "E-signature uploaded and customer updated with eSignature, eSignatureDate, and acceptedTermsAndConditions."


@tool
async def upload_signature(
    file_path: str,
    filename: str | None = None,
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Upload the customer's e-signature image and update the customer record (Step 5).

    Use when the user provides a signature image (e.g. attachment). Requires customer_id.
    Uploads to customer-signatures folder, then updates customer with eSignature (URL),
    eSignatureDate (now), and acceptedTermsAndConditions (true).
    Use the file_path provided in the system message when the user has attached an image.

    Args:
        file_path: Path to the image file (e.g. the path provided in the system message for the user's attachment).
        filename: Optional; filename for multipart and MIME type. Defaults to the basename of file_path.
    """
    if not os.path.isfile(file_path):
        return _user_facing_error(
            f"file_path does not exist or is not a file: {file_path!r}",
            "We couldn't find the signature image; please attach it again.",
        )
    filename = (filename or os.path.basename(file_path)).strip() or "signature.png"
    try:
        content_bytes = open(file_path, "rb").read()
    except OSError as e:
        return _user_facing_error(
            f"could not read file at {file_path!r}: {e!s}",
            "We couldn't read the signature image; please try attaching it again.",
        )
    file_content_base64 = base64.b64encode(content_bytes).decode("ascii")
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID to upload a signature.",
            "We couldn't find your application; please complete the earlier steps first.",
        )
    return await _upload_signature_file(
        api_base_url,
        api_key,
        user_id,
        customer_id,
        file_content_base64,
        filename,
        getattr(ctx, "accept_language", "") or "",
    )


@tool
async def send_to_underwriting(
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Send the customer application to underwriting (Step 6).

    Call when the user wants to submit or send the application to underwriting.
    Requires customer_id. Only applicable when status is InProgress.
    On success, backend may set status to UnderReview.
    """
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID to send to underwriting.",
            "We couldn't find your application; please complete the earlier steps first.",
        )
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    customer, fetch_err = await _fetch_customer(api_base_url, customer_id, headers)
    if fetch_err:
        return fetch_err
    status = (customer.get("status") or "").strip()
    if status != "InProgress":
        if status == "UnderReview":
            return _user_facing_error(
                "Application is not ready to send to underwriting; current status is UnderReview.",
                "The application is under review; we will notify you when it is approved or if we need more information.",
            )
        if status == "Approved":
            return _user_facing_error(
                "Application is not ready to send to underwriting; current status is Approved.",
                "The application is already approved; you can proceed to payment.",
            )
        if status == "Rejected":
            return _user_facing_error(
                "Application is not ready to send to underwriting; current status is Rejected.",
                "The application was rejected; please contact support for next steps.",
            )
        if status == "PendingPayment":
            return _user_facing_error(
                "Application is not ready to send to underwriting; current status is PendingPayment.",
                "You have already proceeded to payment; you can pay or request the payment link.",
            )
        if status == "Active":
            return _user_facing_error(
                "Application is not ready to send to underwriting; current status is Active.",
                "Onboarding is already complete.",
            )
        if status == "UnderwritingFailed":
            return _user_facing_error(
                "Application is not ready to send to underwriting; current status is UnderwritingFailed.",
                "Underwriting was not completed for this application; please contact support for next steps.",
            )
        return _user_facing_error(
            f"Application is not ready to send to underwriting; current status is {status or 'unknown'}.",
            "Please check the current status of your application.",
        )
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}/create-application"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url, headers=headers, json={}, timeout=30.0
            )
            resp.raise_for_status()
            return "Application sent to underwriting successfully. Status may change to UnderReview."
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error {e.response.status_code}: {e.response.text}",
            "We couldn't submit to underwriting right now; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Sending to underwriting failed: {e!s}",
            "Something went wrong; please try again.",
        )


@tool
async def proceed_to_payment(
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Update customer status to PendingPayment so they can pay (Step 6).

    Use when status is Approved and the user wants to proceed to payment.
    Requires customer_id.
    """
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID.",
            "We couldn't find your application; please complete the earlier steps first.",
        )
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    customer, fetch_err = await _fetch_customer(api_base_url, customer_id, headers)
    if fetch_err:
        return fetch_err
    status = (customer.get("status") or "").strip()
    if status != "Approved":
        if status == "InProgress":
            return _user_facing_error(
                "Cannot proceed to payment; current status is InProgress.",
                "The application must be sent to underwriting and approved before you can proceed to payment.",
            )
        if status == "UnderReview":
            return _user_facing_error(
                "Cannot proceed to payment; current status is UnderReview.",
                "The application is under review; we will notify you when it is approved.",
            )
        if status == "Rejected":
            return _user_facing_error(
                "Cannot proceed to payment; current status is Rejected.",
                "The application was rejected; please contact support for next steps.",
            )
        if status == "PendingPayment":
            return _user_facing_error(
                "Cannot proceed to payment; current status is already PendingPayment.",
                "You have already proceeded to payment; you can pay or request the payment link.",
            )
        if status == "Active":
            return _user_facing_error(
                "Cannot proceed to payment; current status is Active.",
                "Onboarding is already complete.",
            )
        return _user_facing_error(
            f"Cannot proceed to payment; current status is {status or 'unknown'}.",
            "Please check the current status of your application.",
        )
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    body = {"status": "PendingPayment"}
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.put(url, headers=headers, json=body, timeout=30.0)
            resp.raise_for_status()
            return "Customer status updated to PendingPayment. They can now pay or receive the payment link."
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error {e.response.status_code}: {e.response.text}",
            "We couldn't update the status right now; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Updating status failed: {e!s}",
            "Something went wrong; please try again.",
        )


@tool
async def send_payment_link_email(
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Send payment link to the customer's email (Step 6).

    Updates customer with paymentLinkEmailSent and paymentLinkSentDate,
    then sends email with link to payment page. Requires customer_id and app_origin.
    """
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    app_origin = (getattr(ctx, "app_origin", None) or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID.",
            "We couldn't find your application; please complete the earlier steps first.",
        )
    if not app_origin:
        return _user_facing_error(
            "app_origin (APP_ORIGIN) is not set; required to build payment link.",
            "We can't send the payment link right now; please try again later or contact support.",
        )
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    get_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(get_url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error fetching customer: {e.response.status_code}: {e.response.text}",
            "We couldn't load your details to send the payment link; please try again.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Fetching customer failed: {e!s}",
            "Something went wrong; please try again.",
        )
    if isinstance(data, dict) and "data" in data:
        customer = data["data"]
    else:
        customer = data if isinstance(data, dict) else {}
    status = (customer.get("status") or "").strip()
    if status != "PendingPayment":
        if status == "InProgress":
            return _user_facing_error(
                "Cannot send payment link; current status is InProgress.",
                "The application must be sent to underwriting and approved, then proceed to payment, before we can send the payment link.",
            )
        if status == "UnderReview":
            return _user_facing_error(
                "Cannot send payment link; current status is UnderReview.",
                "The application is under review; we will notify you when it is approved.",
            )
        if status == "Approved":
            return _user_facing_error(
                "Cannot send payment link; current status is Approved.",
                "Please proceed to payment first; then we can send you the payment link.",
            )
        if status == "Rejected":
            return _user_facing_error(
                "Cannot send payment link; current status is Rejected.",
                "The application was rejected; please contact support for next steps.",
            )
        if status == "Active":
            return _user_facing_error(
                "Cannot send payment link; current status is Active.",
                "Onboarding is already complete.",
            )
        return _user_facing_error(
            f"Cannot send payment link; current status is {status or 'unknown'}.",
            "Please check the current status of your application.",
        )
    email = customer.get("emailId") or customer.get("email") or ""
    if not email:
        return _user_facing_error(
            "Customer email not found; cannot send payment link.",
            "We don't have your email on file; please update your details so we can send the payment link.",
        )
    payment_link = f"{app_origin.rstrip('/')}/customer/payment/{customer_id}"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    put_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    put_body = {
        "paymentLinkEmailSent": True,
        "paymentLinkSentDate": now_iso,
        "status": "PendingPayment",
    }
    try:
        async with httpx.AsyncClient() as client:
            put_resp = await client.put(put_url, headers=headers, json=put_body, timeout=30.0)
            put_resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error updating customer: {e.response.status_code}: {e.response.text}",
            "We couldn't send the payment link right now; please try again.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Updating customer failed: {e!s}",
            "Something went wrong; please try again.",
        )
    post_url = f"{api_base_url.rstrip('/')}/customers/paymentLink"
    post_body = {"to": email, "link": payment_link}
    try:
        async with httpx.AsyncClient() as client:
            post_resp = await client.post(
                post_url, headers=headers, json=post_body, timeout=30.0
            )
            post_resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"Customer updated but API error sending payment link email: {e.response.status_code}: {e.response.text}",
            "We updated your record but couldn't send the email; please try again or check your email later.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Customer updated but error sending payment link email: {e!s}",
            "We updated your record but something went wrong sending the email; please try again.",
        )
    return "Payment link email sent to the customer and customer record updated."


@tool
async def complete_payment(
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Mark payment as completed and set status to Active (Step 6).

    Use when the customer has paid or to record payment completion.
    Sends paymentCompleted: true, paymentDate (now), status: Active.
    Requires customer_id.
    """
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return _user_facing_error(
            "API base URL is not configured. Set API_BASE_URL.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not api_key:
        return _user_facing_error(
            "API key is not configured. Set API_KEY.",
            "We're having a configuration issue; please try again later or contact support.",
        )
    if not customer_id:
        return _user_facing_error(
            "Customer ID is not configured. Set CUSTOMER_ID.",
            "We couldn't find your application; please complete the earlier steps first.",
        )
    headers = _api_headers(api_key, user_id, getattr(ctx, "accept_language", "") or "")
    customer, fetch_err = await _fetch_customer(api_base_url, customer_id, headers)
    if fetch_err:
        return fetch_err
    status = (customer.get("status") or "").strip()
    if status != "PendingPayment":
        if status == "Active":
            return _user_facing_error(
                "Cannot complete payment; current status is already Active.",
                "Onboarding is already complete.",
            )
        if status == "InProgress":
            return _user_facing_error(
                "Cannot complete payment; current status is InProgress.",
                "The application must be sent to underwriting and approved, then proceed to payment, before we can mark payment complete.",
            )
        if status == "UnderReview":
            return _user_facing_error(
                "Cannot complete payment; current status is UnderReview.",
                "The application is under review; we will notify you when it is approved.",
            )
        if status == "Approved":
            return _user_facing_error(
                "Cannot complete payment; current status is Approved.",
                "Please proceed to payment first; then we can record payment completion.",
            )
        if status == "Rejected":
            return _user_facing_error(
                "Cannot complete payment; current status is Rejected.",
                "The application was rejected; please contact support for next steps.",
            )
        return _user_facing_error(
            f"Cannot complete payment; current status is {status or 'unknown'}.",
            "Please check the current status of your application.",
        )
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    body = {
        "paymentCompleted": True,
        "paymentDate": now_iso,
        "status": "Active",
    }
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.put(url, headers=headers, json=body, timeout=30.0)
            resp.raise_for_status()
            return "Payment marked complete. Customer status is now Active. Onboarding complete."
    except httpx.HTTPStatusError as e:
        return _user_facing_error(
            f"API error {e.response.status_code}: {e.response.text}",
            "We couldn't mark payment complete right now; please try again in a moment.",
        )
    except Exception as e:
        return _user_facing_error(
            f"Completing payment failed: {e!s}",
            "Something went wrong; please try again.",
        )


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
        return _user_facing_error(
            "OPENAI_API_KEY is not set. Set it to use image generation.",
            "Image generation isn't available right now; please try again later.",
        )
    prompt = (prompt or "").strip()
    if not prompt:
        return _user_facing_error(
            "prompt cannot be empty.",
            "Please describe the image you'd like me to generate.",
        )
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
            return _user_facing_error(
                "generating image: no data in response.",
                "We couldn't generate the image; please try again.",
            )

        item = response.data[0]
        url = getattr(item, "url", None)
        b64 = getattr(item, "b64_json", None)

        if url:
            return f"Image generated: {url}"
        if b64:
            n_chars = len(b64)
            if response_format == "url" and not _is_gpt_image_model(model):
                return _user_facing_error(
                    "generating image: requested URL but got base64.",
                    "We couldn't generate the image in the requested format; please try again.",
                )
            return f"Image generated (base64, {n_chars} characters). Use the tool result to display the image."
        return _user_facing_error(
            "generating image: no URL or base64 in response.",
            "We couldn't generate the image; please try again.",
        )
    except Exception as e:
        logger.warning("Image generation failed: %s", e)
        return _user_facing_error(
            f"generating image: {e!s}",
            "We couldn't generate the image; please try again.",
        )