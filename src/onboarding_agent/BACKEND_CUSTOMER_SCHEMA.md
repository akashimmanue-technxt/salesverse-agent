# Backend customer schema (reference)

Backend customer documents (MongoDB / API) use the following shape. Use this for alignment with PUT `/api/customers/:id` and POST `/api/customers`. The onboarding agent aligns with the customer stepper in salesverse-fe: CustomerDetailsStep, NeedAnalysisStep, BenefitIllustration, ProposalFormStep, DeclarationFormStep, ConfirmationStep (Steps 1–6). **Agent Report (agentConfidentialReport) is not used in this customer-facing flow.**

## Recommended onboarding flow (Steps 1–6)

1. **Step 1:** Create customer (create_customer); then request Passport or IC upload (upload_kyc_document).
2. **Step 2:** Collect occupation, priority based on needs, risk profile; optional get_customer_products (Find My Plan); save via update_customer (occupation, priorityBasedOnNeeds, riskProfile, productWithPlan).
3. **Step 3:** Plan and premium — update_customer (policyTerm, premiumPayingTermsInYear, premiumFrequency, premium, sumInsured, currency, productWithPlan, kycIdProof, nationality).
4. **Step 4:** Full proposal — update_customer (personal, residentialAddress, documents, health, nominees). Optional: send_preview_email (POST `/api/customers/preview` then PUT isPreviewSent, previewSentDate).
5. **Step 5:** Declaration — upload_signature or update_customer (acceptedTermsAndConditions, eSignature, eSignatureDate). If previewStatus is Rejected, user cannot proceed until status changes.
6. **Step 6:** Confirmation (status-driven): send_to_underwriting (POST create-application), proceed_to_payment (PUT status PendingPayment), send_payment_link_email (PUT + POST paymentLink), complete_payment (PUT paymentCompleted, paymentDate, status Active).

## Create customer (Step 1)

- **create_customer:** Sends full Step 1 payload: fullName, emailId, mobileNumber, dob, age (optional), gender, isProposerSameAsLifeInsured, kycAuthenticationCKYC, kycIdNumber, kycIdProof (optional), nationality, currency (default VND), smokingStatus and health/disclosure defaults (no), status InProgress, payment fields (false/empty). KYC document can be added later via upload_kyc_document.
- **upload_kyc_document:** POST `/api/file-upload/single/file` (multipart: file, folder=customer-onboarding, fileType=image), then PUT customer with kycIdProof (data.fileUrl) and optionally kycIdNumber.

## Update customer (Steps 2–6)

- **update_customer:** Partial updates. Step 2: occupation, priorityBasedOnNeeds, riskProfile, productWithPlan (JSON). Step 3: policyTerm, premiumPayingTermsInYear, premiumFrequency, premium, sumInsured, currency, productWithPlan, kycIdProof, nationality. Step 4: title, fathersName, placeOfBirth, maritalStatus, educationalQualification, residentialStatus, ageProof, idProof, bankStatement, addressProof, residentialAddress (object or JSON string), height, weight, smokingStatus, diagnosed_conditions_diabetes, recent_abnormal_medical_test, recent_symptoms_in_last_6Month, family_heart_history_stroke, pre_existing_conditions, major_surgery_history, hasExistingPolicy, policyNumber, sumAssured, nameOfInsurer, yearOfIssue, existingPolicyProof, nominees (JSON array). Step 5: acceptedTermsAndConditions, eSignature, eSignatureDate, previewStatus, previewReasonForRejection. Step 6: status, paymentCompleted, paymentDate, paymentLinkEmailSent, paymentLinkSentDate, isPreviewSent, previewSentDate.

## Other endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/customers/preview` | POST | Send policy preview email (body: customerId, customerName, email, mobileNumber, profileUrl). Then PUT customer with isPreviewSent, previewSentDate. |
| `/api/customers/{id}/create-application` | POST | Send to underwriting (body: {}). |
| `/api/customers/paymentLink` | POST | Send payment link email (body: to, link). Then PUT customer with paymentLinkEmailSent, paymentLinkSentDate. |
| File upload (signature) | POST | Same host as KYC: folder=customer-signatures, fileType=image. |

## Schema summary

| Category | Backend fields | Agent |
|----------|----------------|--------|
| **Core / Step 1** | fullName, emailId, mobileNumber, dob, age, gender, isProposerSameAsLifeInsured, kycAuthenticationCKYC, kycIdNumber, kycIdProof, nationality, currency, smokingStatus, health defaults, status, payment fields | create_customer, update_customer. |
| **Step 2** | occupation, priorityBasedOnNeeds, riskProfile, productWithPlan | update_customer. |
| **Step 3** | policyTerm, premiumPayingTermsInYear, premiumFrequency, premium, sumInsured, currency, productWithPlan, kycIdProof, nationality | update_customer. |
| **Step 4** | title, fathersName, placeOfBirth, maritalStatus, educationalQualification, residentialStatus, residentialAddress (full object), ageProof, idProof, bankStatement, addressProof, height, weight, smokingStatus, health yes/no fields, nominees | update_customer. No agentConfidentialReport. |
| **Step 5** | acceptedTermsAndConditions, eSignature, eSignatureDate, previewStatus, previewReasonForRejection | update_customer, upload_signature. |
| **Step 6** | status, paymentCompleted, paymentDate, paymentLinkEmailSent, paymentLinkSentDate, isPreviewSent, previewSentDate | update_customer, proceed_to_payment, send_payment_link_email, complete_payment. |

## Field naming

- PUT body uses **camelCase** (e.g. priorityBasedOnNeeds, riskProfile, fullName).
- Some stored fields use **snake_case** (e.g. diagnosed_conditions_diabetes, recent_symptoms_in_last_6Month). The agent sends these as snake_case where the API expects them.

## Context

- After **create_customer** returns, the caller/runtime must set **customer_id** in context so subsequent tools use the new customer.
- **app_origin** (env APP_ORIGIN) is used for preview and payment links (profileUrl, payment link URL).
