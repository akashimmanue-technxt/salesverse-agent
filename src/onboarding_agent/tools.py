"""Define the onboarding agent's API tools."""

import base64
import json
import logging
import os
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
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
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

    Args:
        full_name: Customer's full name.
        email_id: Customer's email address.
        mobile_number: Customer's mobile number (e.g. +91 88382 60060 or 918838260060); spaces are allowed and will be normalized.
        dob: Date of birth in YYYY-MM-DD format (e.g. 1998-01-12).
        is_proposer_same_as_life_insured: True if proposer and life insured are the same.
        kyc_authentication_ckyc: KYC document type: Passport or IC.
        gender: Optional; male, female, or other.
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
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    mobile_number = (mobile_number or "").replace(" ", "").strip()
    if not mobile_number:
        return "Error: mobile_number is required and cannot be empty."
    url = f"{api_base_url.rstrip('/')}/customers"
    headers = _api_headers(api_key, user_id)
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
    height: str | None = None,
    weight: str | None = None,
    smoking_status: str | None = None,
    diagnosed_conditions_diabetes: str | None = None,
    recent_abnormal_medical_test: str | None = None,
    recent_symptoms_in_last_6_month: str | None = None,
    family_heart_history_stroke: str | None = None,
    pre_existing_conditions: str | None = None,
    major_surgery_history: str | None = None,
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
) -> str:
    """Update an existing customer in the backend API.

    Step 2: save needs analysis (occupation, priorityBasedOnNeeds, riskProfile, productWithPlan).
    Step 3: save benefit illustration (policyTerm, premiumPayingTermsInYear, premiumFrequency, premium, sumInsured, currency, productWithPlan, kycIdProof).
    Step 4: save full proposal (personal, residentialAddress, documents, health, nominees).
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
        premium_frequency: e.g. Annual, Monthly (Step 3).
        premium: Premium amount (Step 3).
        sum_insured: Sum insured (Step 3).
        currency: Currency code (Step 3).
        title: Personal title (Step 4).
        fathers_name: Father's name (Step 4).
        place_of_birth: Place of birth (Step 4).
        marital_status: Marital status (Step 4).
        educational_qualification: Education (Step 4).
        residential_status: Residential status (Step 4).
        residential_address: JSON string for full address object: address, country, state, city, postalCode, landmark, telephone, annualIncome, uanNumber (Step 4).
        age_proof: Age proof document URL (Step 4).
        id_proof: ID proof URL (Step 4).
        bank_statement: Bank statement URL (Step 4).
        address_proof: Address proof URL (Step 4).
        height: Height (Step 4).
        weight: Weight (Step 4).
        smoking_status: yes or no (Step 4).
        diagnosed_conditions_diabetes: yes or no (Step 4).
        recent_abnormal_medical_test: yes or no (Step 4).
        recent_symptoms_in_last_6_month: yes or no (Step 4).
        family_heart_history_stroke: yes or no (Step 4).
        pre_existing_conditions: yes or no (Step 4).
        major_surgery_history: yes or no (Step 4).
        has_existing_policy: yes or no (Step 4).
        policy_number: Existing policy number if hasExistingPolicy (Step 4).
        sum_assured: Existing sum assured (Step 4).
        name_of_insurer: Existing insurer name (Step 4).
        year_of_issue: Year of issue (Step 4).
        existing_policy_proof: Existing policy proof URL (Step 4).
        nominees: JSON string array of {id, name, dob, gender, relationship, percentage} (Step 4).
        accepted_terms_and_conditions: True when customer accepts terms (Step 5).
        e_signature: URL of uploaded signature image (Step 5).
        e_signature_date: ISO date of signature (Step 5).
        preview_status: Approved, Rejected, or Pending (Step 5).
        preview_reason_for_rejection: Reason if preview rejected (Step 5).
        status: InProgress, UnderReview, Approved, PendingPayment, Active (Step 6).
        payment_completed: True when payment done (Step 6).
        payment_date: ISO date of payment (Step 6).
        payment_link_email_sent: True when payment link email sent (Step 6).
        payment_link_sent_date: ISO date (Step 6).
        is_preview_sent: True when preview email sent (Step 4).
        preview_sent_date: ISO date when preview sent (Step 4).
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
    if product_with_plan is not None:
        product_with_plan = product_with_plan.strip()
        if not product_with_plan:
            return "Error: product_with_plan cannot be empty when provided."
        try:
            body["productWithPlan"] = json.loads(product_with_plan)
        except json.JSONDecodeError as e:
            return f"Error: product_with_plan must be valid JSON. {e!s}"
    if policy_term is not None:
        body["policyTerm"] = policy_term
    if premium_paying_terms_in_year is not None:
        body["premiumPayingTermsInYear"] = premium_paying_terms_in_year
    if premium_frequency is not None:
        body["premiumFrequency"] = premium_frequency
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
    if height is not None:
        body["height"] = height
    if weight is not None:
        body["weight"] = weight
    if smoking_status is not None:
        body["smokingStatus"] = smoking_status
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
            return "Error: nominees cannot be empty when provided."
        try:
            body["nominees"] = json.loads(nominees)
        except json.JSONDecodeError as e:
            return f"Error: nominees must be valid JSON array. {e!s}"
    if residential_address is not None:
        residential_address = residential_address.strip()
        if residential_address:
            try:
                body["residentialAddress"] = json.loads(residential_address)
            except json.JSONDecodeError as e:
                return f"Error: residential_address must be valid JSON. {e!s}"
    if accepted_terms_and_conditions is not None:
        body["acceptedTermsAndConditions"] = accepted_terms_and_conditions
    if e_signature is not None:
        body["eSignature"] = e_signature
    if e_signature_date is not None:
        body["eSignatureDate"] = e_signature_date
    if preview_status is not None:
        body["previewStatus"] = preview_status
    if preview_reason_for_rejection is not None:
        body["previewReasonForRejection"] = preview_reason_for_rejection
    if status is not None:
        body["status"] = status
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
) -> str:
    """Upload a KYC file to the backend and update the customer with the document URL.

    Used by the upload_kyc_document tool.
    Returns a success message string or an error message starting with "Error:".
    """
    filename = (filename or "document.jpg").strip()
    try:
        content_bytes = base64.b64decode(_sanitize_base64(file_content_base64), validate=True)
    except Exception as e:
        return f"Error: invalid base64 file content: {e!s}"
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
        return f"API error uploading file: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error uploading file: {e!s}"
    if not data.get("success") or not isinstance(data.get("data"), dict):
        return "Error: upload response missing success or data."
    file_url = data["data"].get("fileUrl")
    if not file_url:
        return "Error: upload response missing data.fileUrl."
    put_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    put_headers = _api_headers(api_key, user_id)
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


@tool
async def upload_kyc_document(
    file_content_base64: str,
    filename: str,
    kyc_id_number: str | None = None,
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Upload a KYC document (Passport or IC image) and update the customer with the document URL and optional ID number.

    Use only after a customer has been created (create_customer). Use when the user provides or uploads a Passport or IC image. Uploads the file to the backend,
    then updates the current customer with kycIdProof (file URL) and optionally kycIdNumber.
    The customer ID comes from config; do not ask the user for it.

    Args:
        file_content_base64: Base64-encoded file content (e.g. from a chat attachment).
        filename: Original filename (e.g. pass.jpg) for multipart and MIME type.
        kyc_id_number: Optional IC or passport number to save with the customer.
    """
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID to upload a KYC document."
    return await upload_kyc_file(
        api_base_url,
        api_key,
        user_id,
        customer_id,
        file_content_base64,
        filename,
        kyc_id_number,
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
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID to send preview email."
    headers = _api_headers(api_key, user_id)
    get_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(get_url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return f"API error fetching customer: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error fetching customer: {e!s}"
    if isinstance(data, dict) and "data" in data:
        customer = data["data"]
    else:
        customer = data if isinstance(data, dict) else {}
    customer_name = customer.get("fullName") or "Customer"
    email = customer.get("emailId") or customer.get("email") or ""
    mobile = customer.get("mobileNumber") or customer.get("mobileNumber") or ""
    if not profile_url or not profile_url.strip():
        if not app_origin:
            return "Error: app_origin (APP_ORIGIN) is not set; required to build profile URL for preview."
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
        return f"API error sending preview email: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error sending preview email: {e!s}"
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
        return f"Preview email sent but API error updating customer: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Preview email sent but error updating customer: {e!s}"
    return "Policy preview email sent to the customer and customer record updated with isPreviewSent and previewSentDate."


async def _upload_signature_file(
    api_base_url: str,
    api_key: str,
    user_id: str,
    customer_id: str,
    file_content_base64: str,
    filename: str,
) -> str:
    """Upload signature image and update customer with eSignature, eSignatureDate, acceptedTermsAndConditions."""
    filename = (filename or "signature.png").strip()
    try:
        content_bytes = base64.b64decode(_sanitize_base64(file_content_base64), validate=True)
    except Exception as e:
        return f"Error: invalid base64 file content: {e!s}"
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
        return f"API error uploading file: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error uploading file: {e!s}"
    if not data.get("success") or not isinstance(data.get("data"), dict):
        return "Error: upload response missing success or data."
    file_url = data["data"].get("fileUrl")
    if not file_url:
        return "Error: upload response missing data.fileUrl."
    put_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    put_headers = _api_headers(api_key, user_id)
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
        return f"File uploaded but API error updating customer: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"File uploaded but error updating customer: {e!s}"
    return "E-signature uploaded and customer updated with eSignature, eSignatureDate, and acceptedTermsAndConditions."


@tool
async def upload_signature(
    file_content_base64: str,
    filename: str,
    *,
    runtime: ToolRuntime[Context],
) -> str:
    """Upload the customer's e-signature image and update the customer record (Step 5).

    Use when the user provides a signature image (e.g. attachment). Requires customer_id.
    Uploads to customer-signatures folder, then updates customer with eSignature (URL),
    eSignatureDate (now), and acceptedTermsAndConditions (true).

    Args:
        file_content_base64: Base64-encoded image content.
        filename: Filename (e.g. signature.png).
    """
    ctx = runtime.context
    api_base_url = (ctx.api_base_url or "").strip()
    api_key = ctx.api_key or ""
    user_id = ctx.user_id or ""
    customer_id = (ctx.customer_id or "").strip()
    if not api_base_url:
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID to upload a signature."
    return await _upload_signature_file(
        api_base_url,
        api_key,
        user_id,
        customer_id,
        file_content_base64,
        filename,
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
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID to send to underwriting."
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}/create-application"
    headers = _api_headers(api_key, user_id)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url, headers=headers, json={}, timeout=30.0
            )
            resp.raise_for_status()
            return "Application sent to underwriting successfully. Status may change to UnderReview."
    except httpx.HTTPStatusError as e:
        return f"API error {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error sending to underwriting: {e!s}"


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
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID."
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    headers = _api_headers(api_key, user_id)
    body = {"status": "PendingPayment"}
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.put(url, headers=headers, json=body, timeout=30.0)
            resp.raise_for_status()
            return "Customer status updated to PendingPayment. They can now pay or receive the payment link."
    except httpx.HTTPStatusError as e:
        return f"API error {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error updating status: {e!s}"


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
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID."
    if not app_origin:
        return "Error: app_origin (APP_ORIGIN) is not set; required to build payment link."
    headers = _api_headers(api_key, user_id)
    get_url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(get_url, headers=headers, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        return f"API error fetching customer: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error fetching customer: {e!s}"
    if isinstance(data, dict) and "data" in data:
        customer = data["data"]
    else:
        customer = data if isinstance(data, dict) else {}
    email = customer.get("emailId") or customer.get("email") or ""
    if not email:
        return "Error: Customer email not found; cannot send payment link."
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
        return f"API error updating customer: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error updating customer: {e!s}"
    post_url = f"{api_base_url.rstrip('/')}/customers/paymentLink"
    post_body = {"to": email, "link": payment_link}
    try:
        async with httpx.AsyncClient() as client:
            post_resp = await client.post(
                post_url, headers=headers, json=post_body, timeout=30.0
            )
            post_resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return f"Customer updated but API error sending payment link email: {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Customer updated but error sending payment link email: {e!s}"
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
        return "Error: API base URL is not configured. Set API_BASE_URL."
    if not api_key:
        return "Error: API key is not configured. Set API_KEY."
    if not customer_id:
        return "Error: Customer ID is not configured. Set CUSTOMER_ID."
    url = f"{api_base_url.rstrip('/')}/customers/{customer_id}"
    headers = _api_headers(api_key, user_id)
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
        return f"API error {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return f"Error completing payment: {e!s}"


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