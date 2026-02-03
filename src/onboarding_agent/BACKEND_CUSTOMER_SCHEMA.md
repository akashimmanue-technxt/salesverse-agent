# Backend customer schema (reference)

Backend customer documents (MongoDB / API) use the following shape. Use this for alignment with PUT `/api/customers/:id` and POST `/api/customers`.

## Recommended onboarding flow

1. Create customer first (create_customer); then request Passport or IC upload (upload_kyc_document).
2. Collect occupation, priority based on needs, and risk profile.
3. Then suggest products.

- **create_customer:** Stays minimal only (fullName, emailId, mobileNumber, dob, isProposerSameAsLifeInsured, kycAuthenticationCKYC; optional gender, kycIdNumber). No extension with address, health, product, or payment.
- **update_customer:** May send any of the fields below (partial updates). Phase 4+ fields are added only when the API accepts them.
- **KYC document upload:** Use `upload_kyc_document` tool. It calls POST `/api/file-upload/single/file` (multipart: file, folder=customer-onboarding, fileType=image), then updates the customer with `kycIdProof` (response `data.fileUrl`) and optionally `kycIdNumber`.

## Schema summary

| Category | Backend fields | Agent (update_customer) |
|----------|----------------|--------------------------|
| **Core / Phase 1** | fullName, emailId, mobileNumber, dob, age, gender, isProposerSameAsLifeInsured, kycAuthenticationCKYC, kycIdNumber, kycIdProof, nationality | Supported (camelCase). |
| **Phase 2** | occupation, priorityBasedOnNeeds, riskProfile | Supported. |
| **Address** | residentialAddress: { state, city, telephone } | Add when needed (Phase 4). |
| **Payment / flow** | paymentFrequency, paymentCompleted, paymentLinkEmailSent, acceptedTermsAndConditions, isPreviewSent, status | Add when needed (Phase 5–6). |
| **Health / disclosure** | smokingStatus, diagnosed_conditions_diabetes, recent_abnormal_medical_test, recent_symptoms_in_last_6Month, recent_symptoms_in_last_6Month_details, family_heart_history_stroke, family_heart_history_stroke_details, pre_existing_conditions, pre_existing_conditions_details, major_surgery_history, major_surgery_history_details, hasExistingPolicy | Backend may use snake_case; confirm API contract before adding. |
| **Product / plan** | productWithPlan (nested), policyTerm, premium, premiumPayingTermsInYear, sumInsured, currency | Supported via product_with_plan (JSON string) in update_customer. |
| **Other** | events, todos, nominees, createdBy, updatedBy | Usually server-set; agent does not send. |

## Field naming

- PUT body uses **camelCase** (e.g. priorityBasedOnNeeds, riskProfile, fullName).
- Some stored fields use **snake_case** (e.g. diagnosed_conditions_diabetes). Confirm with backend whether the API accepts camelCase or snake_case for health/disclosure fields.
