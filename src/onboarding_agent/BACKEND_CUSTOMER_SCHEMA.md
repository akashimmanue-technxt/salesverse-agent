# Backend customer schema (reference)

Backend customer documents (MongoDB / API) use the following shape. Use this for alignment with PUT `/api/customers/:id` and POST `/api/customers`. The onboarding agent aligns with the customer stepper in salesverse-fe: CustomerDetailsStep, NeedAnalysisStep, BenefitIllustration, ProposalFormStep, DeclarationFormStep, ConfirmationStep (Steps 1–6). The **AI agent does not fill or submit** the Agent Confidential Report (a human agent does). When the stepper shows the Agent Report (conditions: preview sent and e-signature present), the **customer must wait** until the human agent completes the report before they can proceed from Step 4 to Step 5 (Step 4 "Next" is blocked until the report is completed).

The authoritative flow document (all steps, UI, validation, APIs, cURL) is the **Customer Stepper Flow Doc** plan; this file is the agent-oriented summary. For the full flow document, see the Cursor plan "Customer Stepper Flow Doc" or a copy in this repo if present.

## Step IDs (align with frontend stepper)

| Step | ID                   | Label                    |
| ---- | -------------------- | ------------------------ |
| 1    | customer-details     | Getting to know you      |
| 2    | needs-analysis       | Understanding your needs |
| 3    | benefit-illustration | Finding your plan        |
| 4    | proposal-form        | Application details      |
| 5    | declaration          | Almost there             |
| 6    | confirmation         | All set                  |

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
| **Step 4** | title, fathersName, placeOfBirth, maritalStatus, educationalQualification, residentialStatus, residentialAddress (full object), ageProof, idProof, bankStatement, addressProof, height, weight, smokingStatus, health yes/no fields, nominees | update_customer. Agent Confidential Report filled by human; customer may wait until report is completed before Step 4→5. |
| **Step 5** | acceptedTermsAndConditions, eSignature, eSignatureDate, previewStatus, previewReasonForRejection | update_customer, upload_signature. |
| **Step 6** | status, paymentCompleted, paymentDate, paymentLinkEmailSent, paymentLinkSentDate, isPreviewSent, previewSentDate | update_customer, proceed_to_payment, send_payment_link_email, complete_payment. |

## Agent Confidential Report (HIL)

The Agent Confidential Report is **filled by the human agent**, not the AI. When the stepper requires it (preview sent and e-signature present), the **customer cannot leave Step 4** until the human agent has completed the report. The onboarding agent does not send `agentConfidentialReport` in its payloads but should be aware of this wait so it can set user expectations (e.g. if the customer asks why they cannot proceed, explain that the agent is completing the confidential report).

## HIL tools: conditions and customer waits

**create_customer** does not require approval; the agent may create the customer as soon as Step 1 required fields are collected.

The following tools require **human approval** before execution (HITL). Pre-conditions and customer-facing waits are documented so the agent can set expectations and explain when the user asks.

- **send_preview_email:** Call only when Step 4 proposal data is sufficiently complete (e.g. key fields and at least one nominee). Human approves before the email is sent. No additional customer wait beyond the Agent Report case (if preview sent and e-signature present, customer may wait for the agent report before Step 4→5).
- **send_to_underwriting:** Call only when status is `InProgress`. Human approves before submission. After the call, status becomes `UnderReview`; the **customer waits** until status becomes `Approved` or `Rejected`. The AI should explain "application is under review" when the user asks why they cannot proceed.
- **proceed_to_payment:** Call only when status is `Approved`. Human approves. After the call, status is `PendingPayment`; the customer can then pay or receive the payment link.
- **send_payment_link_email:** Call when status is `PendingPayment`. Human approves. After the call, the customer receives the email and can pay; they may wait for payment confirmation (status → Active).
- **complete_payment:** Call when status is `PendingPayment` (e.g. payment received). Human approves. After the call, status is `Active`; onboarding complete.

## Field naming

- PUT body uses **camelCase** (e.g. priorityBasedOnNeeds, riskProfile, fullName).
- Some stored fields use **snake_case** (e.g. diagnosed_conditions_diabetes, recent_symptoms_in_last_6Month). The agent sends these as snake_case where the API expects them.

## Allowed values (enums)

Use these values in API payloads and when guiding the user so the agent stays aligned with the stepper UI (Customer Stepper Flow Doc §12).

| Field | Allowed values |
|-------|----------------|
| **gender** | `male`, `female`, or empty |
| **kycAuthenticationCKYC** | `Passport`, `IC`, or empty |
| **Health / disclosure (yes/no)** | `yes`, `no` (e.g. smokingStatus, diagnosed_conditions_diabetes, recent_abnormal_medical_test, recent_symptoms_in_last_6Month, family_heart_history_stroke, pre_existing_conditions, major_surgery_history, hasExistingPolicy) |
| **status** | `InProgress`, `UnderReview`, `Approved`, `PendingPayment`, `Active`, `Rejected` |
| **previewStatus** | `Approved`, `Rejected`, `Pending` |
| **premiumFrequency** | `Monthly`, `Quarterly`, `HalfYearly`, `Annual` |
| **title** | `Mr.`, `Mrs.`, `Ms.`, `Dr.`, `Prof.` |
| **maritalStatus** | `Single`, `Married`, `Divorced`, `Widowed` |
| **residentialStatus** | `Resident`, `Non-Resident`, `NRI` |
| **educationalQualification** | `High School`, `Diploma`, `Bachelor's Degree`, `Master's Degree`, `PhD`, `Other` |
| **occupation** (Step 2) | e.g. `Professionals`, `Business Owners`, `Homemaker/Student/Retired`, `High Risk/Manual`, `Hazardous/Special` |
| **priorityBasedOnNeeds** | e.g. `Protection`, `Investment` |
| **riskProfile** | e.g. `Conservative`, `Moderate`, `Aggressive` |
| **currency** | e.g. `Dong`, `Dollar`, `Rupees`, `Yuan`, `Euro` (or VND, USD, etc. as API accepts) |
| **nationality** | e.g. `Vietnamese`, `Non-Vietnamese`, `Malaysian` |

## Health questionnaire and yes follow-up

The agent collects all health and disclosure yes/no fields (smokingStatus, diagnosed_conditions_diabetes, recent_abnormal_medical_test, recent_symptoms_in_last_6_month, family_heart_history_stroke, pre_existing_conditions, major_surgery_history, hasExistingPolicy) and sends them via create_customer (defaults "no") and update_customer. When **hasExistingPolicy** is yes, the agent also collects and sends policy_number, sum_assured, name_of_insurer, year_of_issue, existing_policy_proof.

The stepper UI supports optional **health yes detail blocks** (e.g. disease, duration, complaintsAndDiagnosis, treatment, physician/hospital, uploadReportsOrSupportingDocuments; detail keys like recent_symptoms_in_last_6Month_details, family_heart_history_stroke_details). The agent currently does **not** expose or send these health *_details* structures. If the backend API accepts and stores them, optional parameters and prompt guidance for collecting condition/duration/treatment when the user answers "yes" can be added later.

## Context

- After **create_customer** returns, the caller/runtime must set **customer_id** in context so subsequent tools use the new customer.
- **app_origin** (env APP_ORIGIN) is used for preview and payment links (profileUrl, payment link URL).
